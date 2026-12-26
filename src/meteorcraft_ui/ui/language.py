"""First-run language chooser. Labels are deliberately untranslated."""
import os
import sys

from PyQt5 import QtCore
from PyQt5.QtWidgets import QApplication, QMessageBox

from meteor_align.i18n import LANGUAGES, save_language
from ..qt_runtime import prepare_qt


_app = None  # PyQt aborts the process if the only reference to the QApplication is dropped


def create_application():
    """The one QApplication; HiDPI attributes must be set before it exists."""
    global _app
    prepare_qt()
    if sys.platform == "win32":  # own taskbar identity, else the window is grouped under python.exe's icon
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MeteorCraft.MeteorCraft")
    if (app := QApplication.instance()) is None:
        QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling)
        QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps)
        app = QApplication([sys.argv[0]])
    _app = app
    return app


def first_run_language(settings_dir):
    """Ask before any UI module is imported: module-level tr() constants are fixed at import time."""
    create_application()
    if code := choose_language(settings_dir):
        os.environ["METEOR_LANG"] = code


def choose_language(settings_dir):
    """Ask once; return the chosen code, or None if the dialog was dismissed."""
    box = QMessageBox()
    box.setWindowTitle("MeteorCraft")
    box.setText("Choose your language / 选择界面语言")
    buttons = {box.addButton(name, QMessageBox.AcceptRole): code for code, name in LANGUAGES.items()}
    box.exec_()
    code = buttons.get(box.clickedButton())
    if code:
        try:
            save_language(settings_dir, code)
        except OSError:
            pass  # still honour the choice for this session; we will ask again next launch
    return code
