"""Read-only processing report dialog."""
from PyQt6 import QtWidgets


def show_report(parent, title, message):
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.resize(560, 380)
    layout = QtWidgets.QVBoxLayout(dialog)
    report = QtWidgets.QPlainTextEdit(message)
    report.setReadOnly(True)
    layout.addWidget(report)
    buttons = QtWidgets.QDialogButtonBox()
    buttons.addButton("关闭", QtWidgets.QDialogButtonBox.ButtonRole.RejectRole)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.exec()
