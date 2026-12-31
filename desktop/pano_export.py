"""Direct export of the current framing using the delivery inspector's controls."""
from pathlib import Path

from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QVBoxLayout

from controls import field
from export_ui import Settings
from localization import tr
import meteor as ui
from processing import STORE


def options_dialog(parent, pano):
    dialog = QDialog(parent)
    dialog.setWindowTitle(tr("导出全景图"))
    dialog.resize(448, min(580, max(320, dialog.screen().availableGeometry().height() - 96)))
    outer = QVBoxLayout(dialog)
    outer.addWidget(ui._note(tr("从原片导出当前构图，不替换工程中已采用的底图。")))
    scroll = ui._scroll_area()
    body, layout = ui._body(gap=8, side=4)
    scroll.setWidget(body)
    outer.addWidget(scroll, 1)
    settings = Settings(parent, body, layout, pano, parent.destination or Path.home()/"Pictures", direct=True)
    layout.addStretch()
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok)
    ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
    ok.setText(tr("导出全景图"))
    ok.setEnabled(False)
    settings.ready.connect(ok.setEnabled)
    buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("取消"))
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)

    def choose():
        selected = QFileDialog.getExistingDirectory(dialog, tr("选择全景输出目录"), str(settings.destination()))
        if selected:
            settings.target = Path(selected)
            show_destination()
            settings.show_options()

    def show_destination():
        path = settings.destination()
        folder.setText((path.name or str(path)) + "…")
        folder.setToolTip(str(path))

    folder = ui._button(parent, "", choose)
    folder.setAccessibleName("选择全景输出目录")
    show_destination()
    outer.addWidget(field("输出位置", folder))
    outer.addWidget(buttons)
    try:
        if dialog.exec() != QDialog.DialogCode.Accepted or not ok.isEnabled():
            return None
        return dict(options=settings.settings.copy(), delivery=False, work_parent=str(settings.work_parent()),
                    output_parent=str(settings.destination()), destination=str(settings.destination()))
    finally:
        settings.stop()
        dialog.deleteLater()
