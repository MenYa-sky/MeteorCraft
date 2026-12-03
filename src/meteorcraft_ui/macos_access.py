"""Offer the macOS privacy settings once per user of the installed app."""
from PyQt5 import QtCore, QtGui, QtWidgets


def offer_full_disk_access(window):
    settings = QtCore.QSettings("MeteorCraft", "MeteorCraft")
    key = "permissions/fullDiskAccessPromptShown"
    if settings.value(key, False, type=bool):
        return
    dialog = QtWidgets.QMessageBox(window)
    dialog.setWindowTitle("文件访问权限")
    dialog.setText("允许 MeteorCraft 访问不同位置的工程和素材？")
    dialog.setInformativeText(
        "如果希望在多个受保护目录间工作，可以在“完全磁盘访问权限”中添加并启用"
        "“应用程序”里的 MeteorCraft。此权限允许应用访问包括个人数据在内的受保护文件。"
        "你也可以稍后按目录授权。"
    )
    configure = dialog.addButton("打开系统设置", QtWidgets.QMessageBox.AcceptRole)
    later = dialog.addButton("稍后", QtWidgets.QMessageBox.RejectRole)
    dialog.setDefaultButton(later)
    dialog.setEscapeButton(later)
    settings.setValue(key, True)
    settings.sync()
    dialog.exec_()
    if dialog.clickedButton() is configure:
        url = QtCore.QUrl("x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles")
        if not QtGui.QDesktopServices.openUrl(url):
            QtWidgets.QMessageBox.information(
                window, "系统设置", "请打开“系统设置 → 隐私与安全性 → 完全磁盘访问权限”。")
