"""Exercise live appearance changes and exit during a storage refresh.

Run with an existing local .mcproj panorama, in the project Python or bundled Python.
No display or input automation is required.
"""
from pathlib import Path
import os
import sys
import traceback
from uuid import uuid4
os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parent))
from main import application,Window,Qt
from PyQt6.QtCore import QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QTabWidget,QDialogButtonBox,QComboBox
from PyQt6 import sip
import processing as p,preferences,project_session,task_center
from theme import themed_icon
from art import _render_icon

def raise_error(*args):
    traceback.print_exception(*args,file=sys.stderr)
    os._exit(2)


def run(path):
    sys.excepthook=raise_error
    directory=Path.cwd()/'.cache/finish82'/uuid4().hex
    preferences.FILE=directory/'settings.json'
    task_center.RECORDS=directory/'tasks'
    project_session.HOME=directory/'recovery'
    app=application()
    window=Window()
    window.confirm_leave=lambda:True
    window.preferences.update(auto_sky=False,recovery=False)
    window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    window.show()
    window.replace_document(p.restore(path))
    window.go(4)
    def change():
        dlg=app.activeModalWidget()
        tabs=dlg.findChild(QTabWidget)
        tabs.setCurrentIndex(2)
        for box in tabs.widget(2).findChildren(QComboBox):box.setCurrentIndex(1)
        dlg.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
    def dismiss():
        dlg=app.activeModalWidget()
        dlg.findChild(QTabWidget).setCurrentIndex(3)
        dlg.reject()
    def exercise():
        QTimer.singleShot(60,change)
        window.preferences_dialog()
        assert preferences.read()['language']=='en'
        QTest.qWait(270)
        window.go(1)
        QTest.qWait(140)
        window.go(4)
        QTest.qWait(270)
        QTimer.singleShot(60,dismiss)
        window.preferences_dialog()
        window.close()
    QTimer.singleShot(200,exercise)
    rc=app.exec()
    themed_icon.cache_clear()
    _render_icon.cache_clear()
    assert rc==0 and sip.isdeleted(window)
    print('Settings, estimate switch and window shutdown passed')


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(strict=True))
