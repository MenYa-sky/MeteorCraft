"""First-run language chooser. Labels are deliberately untranslated."""
from PyQt5.QtWidgets import QMessageBox

from meteor_align.i18n import LANGUAGES, save_language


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
