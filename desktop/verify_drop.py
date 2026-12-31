"""Exercise Qt's actual widget drop dispatch, role chooser and scan worker."""
import os
from pathlib import Path
import sys
import traceback
from tempfile import TemporaryDirectory

os.environ['QT_QPA_PLATFORM']='windows' if '--native' in sys.argv else 'offscreen'
from PyQt6.QtCore import QMimeData, QPointF, Qt, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QPushButton, QLineEdit
import numpy as np
import tifffile
from main import application
from workbench import ProcessingWindow
from drop_import import collect_tiffs, ImportDialog


def verify(photo):
    stamp = photo.stat()
    app = application()
    window = ProcessingWindow()
    import task_center,project_session
    from processing import WORK
    task_center.RECORDS=WORK/'drop-check'/'tasks'
    project_session.HOME=WORK/'drop-check'/'recovery'
    window.recovery_path=project_session.HOME/window.recovery_path.name
    window.confirm_leave = lambda: True
    window.setWindowFlag(Qt.WindowType.Tool)
    window.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus)
    window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    window.move(-18000,-18000)
    if app.platformName() == 'windows':
        open_dialog = ImportDialog.open
        def hidden_open(dialog):
            dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            dialog.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            open_dialog(dialog)
        ImportDialog.open = hidden_open
    window.show()
    QTest.qWait(180)
    copy = Qt.DropAction.CopyAction
    move = Qt.DropAction.MoveAction
    local = QUrl.fromLocalFile(str(photo))

    def drag(target, urls, actions=copy|move, leave=False):
        receiver = target if target is window.canvas else window
        pos = target.mapTo(receiver, target.rect().center())
        mime = QMimeData()
        mime.setUrls(urls)
        args = (actions, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        enter = QDragEnterEvent(pos, *args)
        app.sendEvent(receiver.windowHandle(), enter)
        if not enter.isAccepted():
            return False
        assert enter.dropAction() == copy
        if leave:
            assert window.drop_active
            QTest.qWait(60)
            assert not window.canvas.last_error
            app.sendEvent(receiver.windowHandle(), QDragLeaveEvent())
            assert not window.drop_active
            return True
        drop = QDropEvent(QPointF(pos), *args)
        app.sendEvent(receiver.windowHandle(), drop)
        assert not window.drop_active
        return drop.isAccepted()

    def finish_scan():
        for _ in range(600):
            QTest.qWait(50)
            if not window.task:break
        assert not window.task and not window.last_error,window.last_error
        assert not window.doc['issues'],window.doc['issues']
        QTest.qWait(160)

    try:
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'.cache') as folder:
            root = Path(folder)
            for name in ('c.TIF','A.tiff','b.jpg'):
                (root/name).touch()
            (root/'sub').mkdir()
            (root/'sub'/'deep.tif').touch()
            assert collect_tiffs([root,root/'A.tiff']) == [str(root/'A.tiff'),str(root/'c.TIF')]
            assert drag(window.canvas,[QUrl.fromLocalFile(folder)])
            assert '2 张' in window.drop_dialog.layout().itemAt(0).widget().text()
            window.drop_dialog.reject()
            for name in ('c.TIF','A.tiff'):
                tifffile.imwrite(root/name,np.full((384,512,3),2048,dtype=np.uint16),photometric='rgb')
            assert drag(window.canvas,[QUrl.fromLocalFile(folder),QUrl.fromLocalFile(str(root/'c.TIF'))])
            window.drop_dialog.findChild(QPushButton,'drop_pano').click()
            finish_scan()
            assert [Path(p['path']).name for p in window.doc['photos']]==['A.tiff','c.TIF']
            window.undo()
            QTest.qWait(180)
            assert not window.doc['photos']
        assert not drag(window.canvas,[QUrl('https://example.invalid/file.tif')])
        assert not drag(window.canvas,[local],move)
        assert not drag(window.canvas,[QUrl.fromLocalFile(__file__)])
        assert drag(window.canvas,[local],leave=True)
        for page in range(5):
            window.go(page)
            QTest.qWait(130)
            for target in (window.canvas,window.left,window.right,window.tray):
                assert drag(target,[local,local]), (page,target)
                dialog = window.drop_dialog
                assert isinstance(dialog,ImportDialog)
                default={2:'ha',3:'meteor'}.get(page,'pano')
                assert dialog.findChild(QPushButton,'drop_'+default).isDefault()
                assert '1 张' in dialog.layout().itemAt(0).widget().text()
                QTest.keyClick(dialog,Qt.Key.Key_Escape)
                assert not window.drop_dialog and not window.task and not window.doc['photos']
        window.go(0)
        window.mode(1)
        QTest.qWait(180)
        for target in (window.grid,window.tray.findChild(QLineEdit)):
            assert target and drag(target,[local])
            window.drop_dialog.reject()
        window.query = 'no-matching-material'
        window.assetBin = 3
        for role in ('pano','pano','ha','meteor'):
            assert drag(window.grid,[local,local])
            dialog = window.drop_dialog
            dialog.findChild(QPushButton,'drop_'+role).click()
            assert window.task and not window.drop_dialog
            assert not drag(window.grid,[local])
            finish_scan()
            assert sum(p['role']==role for p in window.doc['photos']) == 1
            assert window.indices[0] in window.order()
        assert len(window.doc['photos'])==3
        assert stamp.st_mtime_ns == photo.stat().st_mtime_ns and stamp.st_size == photo.stat().st_size
        print('PASS 5 workspaces, 20 targets, grid/search, folders, cancel, copy-only, busy, 3 roles, repeat, original stamp')
    finally:
        window.close()


if __name__ == '__main__':
    def fail(*error):
        traceback.print_exception(*error,file=sys.stdout)
        os._exit(2)
    sys.excepthook=fail
    verify(Path(sys.argv[1]).resolve(strict=True))
