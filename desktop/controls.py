"""V2.1 inspector controls, retaining the Qt input and accessibility behavior."""
from functools import partial

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QPainter, QColor
from PyQt6.QtWidgets import QWidget, QComboBox, QCheckBox, QHBoxLayout, QLabel, QPushButton, QStyledItemDelegate, QStyleOptionButton, QStyle

from art import icon


class CheckBox(QCheckBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        if self.isChecked():
            option = QStyleOptionButton()
            self.initStyleOption(option)
            rect = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, self)
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            from PyQt6.QtGui import QPen
            from PyQt6.QtCore import QPointF
            from theme import current_theme
            mark='#ffffff' if current_theme()=='light' else '#121416'
            p.setPen(QPen(QColor(mark if self.isEnabled() else '#58595b'), 1.8))
            p.translate(rect.topLeft())
            p.scale(rect.width()/14, rect.height()/14)
            p.drawPolyline(QPointF(3,7), QPointF(6,10), QPointF(11,4))


class _Option(QStyledItemDelegate):
    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        fm = option.fontMetrics
        return QSize(max(size.width(), fm.horizontalAdvance(str(index.data() or ''))+26),
                     max(26, fm.height()+10, size.height()))


class ComboBox(QComboBox):
    def __init__(self,*args):
        super().__init__(*args)
        from PyQt6.QtWidgets import QListView
        view=QListView()
        view.setStyleSheet('QListView{background:#252628;color:#d7d9dc;border:1px solid #3a3b3e;padding:3px;outline:0}'
                           'QListView::item{min-height:26px;padding:0 8px;border-left:2px solid transparent}'
                           'QListView::item:hover{background:#393b3f}'
                           'QListView::item:selected{background:#424347;color:#ffffff;border-left-color:#ff604e}')
        self.setView(view)
        self.setItemDelegate(_Option(view))
        view.setUniformItemSizes(True)
        self.setMinimumHeight(24)

    def sizeHintForOptions(self):
        fm=self.view().fontMetrics()
        return max((fm.horizontalAdvance(self.itemText(i)) for i in range(self.count())), default=0)

    def showPopup(self):
        from PyQt6.QtGui import QPalette
        from theme import theme_color
        view=self.view()
        view.setMinimumWidth(min(self.screen().availableGeometry().width()-12,
                                 max(self.width(), self.sizeHintForOptions()+36)))
        palette=view.palette()
        for role,color,usage in [('Base','#252628','surface'),('Window','#252628','surface'),
                                 ('Text','#d7d9dc','ink'),('Highlight','#424347','surface'),
                                 ('HighlightedText','#ffffff','ink')]:
            palette.setColor(getattr(QPalette.ColorRole,role),theme_color(color,usage))
        view.setPalette(palette)
        super().showPopup()

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        icon('down', 14, '#acaeb2').paint(p, self.width()-22, (self.height()-14)//2, 14, 14)


def info_label(text, color):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setProperty('info', True)
    label.setStyleSheet(f'color:{color};background:transparent')
    label.setMinimumWidth(0)
    return label


def field(title, control):
    widget = QWidget()
    row = QHBoxLayout(widget)
    row.setContentsMargins(0,0,0,0)
    row.setSpacing(8)
    label = info_label(title, '#bfc1c4')
    label.setFixedWidth(70)
    label.setBuddy(control)
    row.addWidget(label)
    control.setMinimumWidth(0)
    control.setFixedHeight(28)
    if isinstance(control,QComboBox):
        control.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    row.addWidget(control,1)
    return widget


class _Tab(QPushButton):
    def paintEvent(self,event):
        super().paintEvent(event)
        if self.property('selected'):
            p = QPainter(self)
            inset = round(self.width()*.14)
            p.fillRect(inset,self.height()-2,self.width()-2*inset,2,QColor('#ff604e'))


def inspector_tabs(host, entries, index, select):
    tabs = QWidget()
    tabs.setObjectName('inspectorTabs')
    height = 32 if host.height()<=720 else 33 if host.height()<=810 else 39
    tabs.setFixedHeight(height)
    tabs.setStyleSheet(
        '#inspectorTabs{background:#262729;border-bottom:1px solid #101113}'
        'QPushButton{background:transparent;border:0;border-radius:0;padding:0 4px;color:#aeb1b4;font-size:13px}'
        'QPushButton[selected="true"]{color:#f8f8fa;font-weight:600}'
        'QPushButton:hover{background:#313235}')
    row = QHBoxLayout(tabs)
    row.setContentsMargins(0,0,0,0)
    row.setSpacing(0)
    for i,(title,glyph) in enumerate(entries):
        button = _Tab(title)
        active = i == index
        button.setProperty('selected',active and len(entries)>1)
        button.setIcon(host.icon(glyph,16,'#ff604e' if active else '#aeb1b4'))
        button.setIconSize(QSize(20,16))
        button.setFixedHeight(height-1)
        if len(entries)==1:
            button.setStyleSheet('text-align:left;padding-left:16px;font-weight:600;color:#f8f8fa')
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        else:
            button.clicked.connect(partial(select,i))
        row.addWidget(button,1)
    return tabs


def footer(widget):
    widget.setObjectName('inspectorFooter')
    widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
    widget.setStyleSheet('#inspectorFooter{background:#252628;border-top:1px solid #101113}')
