"""Read-only processing report dialog."""
from meteor_align.i18n import tr
from PyQt5 import QtWidgets


def show_report(parent, title, message):
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.resize(560, 380)
    layout = QtWidgets.QVBoxLayout(dialog)
    report = QtWidgets.QPlainTextEdit(message)
    report.setReadOnly(True)
    layout.addWidget(report)
    buttons = QtWidgets.QDialogButtonBox()
    buttons.addButton(tr("关闭"), QtWidgets.QDialogButtonBox.RejectRole)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.exec_()
