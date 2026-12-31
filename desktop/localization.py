"""Translate the display boundary only. Document values, shortcuts and paths stay stable."""
import re
from PyQt6.QtCore import QEvent, QObject, QSignalBlocker
from PyQt6.QtWidgets import (QAbstractButton,QComboBox,QDialog,QLabel,QLineEdit,
    QListWidget,QMenu,QTabWidget,QWidget)
from english import EN

_language='zh'
_words=re.compile(r'[\u4e00-\u9fff]+')
# Protect paths, rich text tags and filenames even when they contain UI words.
_segments=re.compile(r'(<[^>]*>|(?:[A-Za-z]:[\\/]|\\\\)[^\n]*|[^\n<>·\t/\\]*?\.(?:tiff?|mcproj|png|jpg|json|log)(?=\s|$))',re.I)
_punctuation=str.maketrans({'，':', ','。':'. ','？':'?','、':', ','（':' (','）':')','：':': ','；':'. '})


def set_language(language):
    global _language
    _language=language


def tr(text):
    if _language!='en' or not isinstance(text,str):return text
    if not _words.search(text):return text
    if text in EN:return EN[text]
    pieces=_segments.split(text)
    def lookup(match):
        key=match[0]
        if key in EN:return EN[key]
        for suffix in ('完成','失败','已取消'):
            if key.endswith(suffix) and key[:-len(suffix)] in EN:
                return EN[key[:-len(suffix)]]+' · '+EN[suffix]
        return key
    for i in range(0,len(pieces),2):
        part=pieces[i]
        if _words.search(part):
            pieces[i]=_words.sub(lookup,part).translate(_punctuation)
    return ''.join(pieces).rstrip()


def choose_item(parent,title,label,items,current,editable):
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QDialogButtonBox, QVBoxLayout
    from controls import ComboBox
    dialog=QDialog(parent)
    dialog.setWindowTitle(tr(title))
    layout=QVBoxLayout(dialog)
    layout.setContentsMargins(16,14,16,14)
    layout.setSpacing(10)
    caption=QLabel(tr(label))
    caption.setTextFormat(Qt.TextFormat.PlainText)
    caption.setWordWrap(True)
    caption.setMaximumWidth(460)
    layout.addWidget(caption)
    combo=ComboBox(dialog)
    combo.setEditable(editable)
    combo.addItems([tr(name) for name in items])
    combo.setCurrentIndex(current)
    combo.setMinimumSize(240,28)
    caption.setBuddy(combo)
    layout.addWidget(combo)
    standard=QDialogButtonBox.StandardButton
    buttons=QDialogButtonBox(standard.Ok|standard.Cancel)
    buttons.button(standard.Ok).setText(tr("确定"))
    buttons.button(standard.Cancel).setText(tr("取消"))
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    combo.setFocus()
    try:
        if dialog.exec() and 0<=combo.currentIndex()<len(items):
            return items[combo.currentIndex()],True
        return "",False
    finally:
        dialog.deleteLater()


class Presentation(QObject):
    def eventFilter(self,obj,e):
        if _language!='en' or e.type() not in (QEvent.Type.Polish,QEvent.Type.Show) or not isinstance(obj,QWidget):return False
        if obj.isWindow():obj.setWindowTitle(tr(obj.windowTitle()))
        if obj.toolTip():obj.setToolTip(tr(obj.toolTip()))
        if obj.accessibleName():obj.setAccessibleName(tr(obj.accessibleName()))
        if isinstance(obj,(QLabel,QAbstractButton)):
            if not obj.property('literalText') and obj.text()!=tr(obj.text()):obj.setText(tr(obj.text()))
        elif isinstance(obj,QComboBox) and not obj.isEditable():
            with QSignalBlocker(obj):
                for i in range(obj.count()):
                    label=obj.itemText(i)
                    if tr(label)!=label:obj.setItemText(i,tr(label))
        elif isinstance(obj,QLineEdit):
            obj.setPlaceholderText(tr(obj.placeholderText()))
        elif isinstance(obj,QMenu):
            for action in obj.actions():action.setText(tr(action.text()))
        elif isinstance(obj,QTabWidget):
            for i in range(obj.count()):obj.setTabText(i,tr(obj.tabText(i)))
        elif isinstance(obj,QListWidget):
            for i in range(obj.count()):
                item=obj.item(i)
                item.setText(tr(item.text()))
        return False


def install_language(app,language):
    set_language(language)
    app.presentation=Presentation(app)
    app.installEventFilter(app.presentation)
