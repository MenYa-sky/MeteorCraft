"""Shared controls. Layout dimensions are in device-independent pixels."""
from localization import tr
from functools import partial
from PyQt6.QtCore import Qt, QPointF, QSize
from PyQt6.QtGui import QIcon, QPainter, QColor, QPolygonF, QFontMetrics
from PyQt6.QtWidgets import QWidget, QToolButton, QLabel, QHBoxLayout
from art import icon, PAGES, MODES
from viewport import clamp
from theme import theme_color

K=Qt.Key
SEAM='#101113'
STYLE="""
QWidget {color:#d7d9dc;font-family:'Segoe UI','Microsoft YaHei UI';font-size:12px;}
QLabel {background:transparent;}
QPushButton,QToolButton {background:#343639; border:0; border-radius:3px; padding:3px 8px;}
QToolButton {padding:3px;}
QPushButton:hover,QToolButton:hover {background:#414348;}
QPushButton:checked,QToolButton:checked,QPushButton:pressed {background:#494b50;color:white;}
QPushButton:disabled,QToolButton:disabled {color:#737577;}
QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox,QListView {background:#18191b; border:1px solid #393b3e;
 border-radius:3px; padding:2px 4px; selection-background-color:#635052;}
QLineEdit:focus,QSpinBox:focus {border-color:#ff745a;}
QComboBox {padding:0 8px; border-radius:4px;}
QComboBox::drop-down {width:24px; border:0;}
QComboBox::down-arrow {image:none;}
QCheckBox {spacing:8px;}
QCheckBox::indicator {width:12px;height:12px;background:#18191b;border:1px solid #686b70;border-radius:3px;}
QCheckBox::indicator:checked {background:#c4c7ca;border-color:#c4c7ca;}
QCheckBox::indicator:focus,QCheckBox::indicator:hover {border-color:#ff806f;}
QCheckBox:disabled {color:#808287;}
QAbstractScrollArea {border:none;background:transparent;}
QScrollArea>QWidget>QWidget {background:transparent;}
QScrollBar:vertical {width:7px;background:#1d1e20;margin:0;}
QScrollBar:horizontal {height:7px;background:#1d1e20;margin:0;}
QScrollBar::handle {background:#525457;border-radius:3px;min-width:18px;min-height:18px;}
QScrollBar::handle:hover {background:#85878a;}
QScrollBar::add-line,QScrollBar::sub-line {height:0;width:0;}
QScrollBar::add-page,QScrollBar::sub-page {background:transparent;}
QSlider::groove:horizontal {height:3px;background:#0e1012;border-radius:1px;}
QSlider::sub-page:horizontal {background:#909398;}
QSlider::handle:horizontal {width:9px;margin:-3px 0;background:#dddfe1;border-radius:4px;}
QSlider::handle:horizontal:hover {background:#ff795e;}
QMenu,QToolTip {background:#27282b;color:#e2e2e4;border:1px solid #454649;padding:5px;}
QMenu::item {padding:6px 22px 6px 16px;}
QMenu::item:selected {background:#434547;}
QMenu::separator {height:1px;background:#151618;margin:4px;}
QDialog,QMessageBox,QInputDialog {background:#232426;}
"""

def surface(name,color):
    w=QWidget()
    w.setObjectName(name)
    w.setStyleSheet(f'#{name}{{background:{color};}}')
    return w


def row(parent=None,gap=2,margin=0):
    w=QWidget(parent)
    layout=QHBoxLayout(w)
    layout.setContentsMargins(margin,0,margin,0)
    layout.setSpacing(gap)
    return w


def label(parent,text,style=''):
    l=QLabel(text)
    l.setTextFormat(Qt.TextFormat.PlainText)
    if style:l.setStyleSheet(style)
    parent.layout().addWidget(l)
    return l


def separator(parent,height=17):
    line=surface('toolDivider','#393a3d')
    line.setFixedSize(1,height)
    parent.layout().addWidget(line)


class PanelButton(QToolButton):
    """Center the icon/text pair with the same 7 px gap at every DPI."""
    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        active=self.property('active')
        if self.isDown() or self.underMouse() or active:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme_color('#494b50' if self.isDown() else '#383a3d' if self.underMouse() else '#37383b','surface'))
            p.drawRoundedRect(self.rect(),4,4)
        width=self.fontMetrics().horizontalAdvance(tr(self.text()))
        x=(self.width()-(25+width if width else 18))//2
        self.icon().paint(p,x,5,18,18)
        p.setPen(theme_color('#f5f6f8' if active else '#c0c2c5'))
        p.drawText(x+25,0,width+1,self.height(),Qt.AlignmentFlag.AlignVCenter,self.text())


def button(parent,text,slot,glyph='',tip='',active=False,kind='',size=16,*,compact=False):
    b=PanelButton() if kind=='panel' else QToolButton()
    b.setText(tr(text))
    b.setAccessibleName(tip or text)
    b.setToolTip(tip)
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if glyph:
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon if kind=='nav'
                             else Qt.ToolButtonStyle.ToolButtonTextBesideIcon if text
                             else Qt.ToolButtonStyle.ToolButtonIconOnly)
        color='#aaadb2' if kind=='nav' else '#c3c5ca'
        if active:color='#f5f6f8' if kind=='panel' else '#ff604e'
        b.setIcon(glyph if isinstance(glyph,QIcon) else icon(glyph,18 if kind=='panel' else size,color))
        b.setIconSize(QSize(size,size))
    style='background:transparent;padding:3px 5px;'
    if kind=='nav':
        style=f'font-size:{13 if size==27 else 11 if compact else 12}px;border-radius:0;border-bottom:3px solid transparent;'
        style+='background:#212224;color:white;border-bottom-color:#ff604e;' if active else 'background:transparent;color:#aaadb2;'
    elif kind=='seg':
        style='padding:0;'+('background:#424347;color:white;' if active else 'background:transparent;color:#acafb3;')
    elif kind=='panel':
        b.setProperty('active',active)
    elif kind=='brand':style+='font-weight:700;font-size:14px;color:#f7f7f7;'
    elif active:style+='background:#433030;color:#ff765e;'
    b.setStyleSheet('QToolButton{'+style+'} QToolButton:hover{background:#383a3d;} QToolButton:pressed{background:#494b50;}')
    def invoke(checked=False):
        window=b.window()
        window._menu_origin=b
        try:slot()
        finally:window._menu_origin=None
    b.clicked.connect(invoke)
    parent.layout().addWidget(b)
    return b


class Grip(QWidget):
    start=None
    def __init__(self,h):
        super().__init__(h)
        self.h=h
        self.setCursor(Qt.CursorShape.SplitHCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName('调整 Hα 图层节点宽度')
        self.setToolTip(tr('拖动或左右方向键调宽 · 双击或 Home 复位'))

    def paintEvent(self,e):
        p=QPainter(self)
        active=self.underMouse() or self.hasFocus() or self.start is not None
        if active:p.fillRect(5,0,2,self.height(),theme_color('#ff604e','accent'))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme_color('#ff806f' if active else '#62646a','accent'))
        p.drawRoundedRect(4,self.height()//2-17,4,34,2,2)

    def enterEvent(self,event):self.update()
    def leaveEvent(self,event):self.update()

    def mousePressEvent(self,e):
        self.start=e.globalPosition().x()+self.h.right.width()+2

    def mouseMoveEvent(self,e):
        if self.start is not None:self.h.resize_nodes(round(self.start-e.globalPosition().x()))

    def mouseReleaseEvent(self,e):
        self.start=None
        self.update()

    def mouseDoubleClickEvent(self,e):
        self.h.resize_nodes(None)

    def keyPressEvent(self,e):
        if e.key() in (K.Key_Home,K.Key_Return,K.Key_Enter):self.h.resize_nodes(None)
        elif e.key() in (K.Key_Left,K.Key_Right):
            step=1 if e.modifiers()&Qt.KeyboardModifier.ShiftModifier else 10
            self.h.resize_nodes(self.h.right.width()+2+(step if e.key()==K.Key_Left else -step))
        else:super().keyPressEvent(e)


class Histogram(QWidget):
    def __init__(self,h):
        super().__init__(h)
        self.h=h
        self.rgb=not getattr(h,'preferences',{}).get('luminance',False)
        self.setToolTip(tr('单击切换 RGB 与亮度直方图 · 当前图像采样'))

    def mousePressEvent(self,e):
        self.rgb=not self.rgb
        self.update()

    def paintEvent(self,e):
        p=QPainter(self)
        w,h=self.width(),self.height()
        p.fillRect(self.rect(),theme_color('#202123','surface'))
        p.fillRect(0,0,w,2,theme_color(SEAM,'border'))
        title,info,chart=self.metrics
        if info:p.fillRect(0,h-info,w,1,theme_color('#393a3d','border'))
        p.fillRect(0,2,w,title,theme_color('#262729','surface'))
        p.fillRect(0,1+title,w,1,theme_color('#17181a','border'))
        font=self.font()
        font.setPixelSize(14 if title==39 else 13)
        font.setWeight(font.Weight.DemiBold)
        p.setFont(font)
        p.setPen(theme_color('#dddfe0'))
        p.drawText(15,7+title//2,tr('直方图'))
        canvas=self.h.canvas
        loader=canvas.loaders[canvas.keys()[-1]]
        src=loader.source if not loader.problem and not loader.loading else None
        rgb=self.rgb and (src is None or len(src.hist)==3)
        font.setPixelSize(11)
        font.setWeight(font.Weight.Normal)
        p.setFont(font)
        p.drawText(w-54,6+title//2,tr('RGB' if rgb else '亮度'))
        icon('down',12).paint(p,w-25,title//2-4,12,12)
        x,y=13,title+(6 if title==30 else 10)
        a,b=w-26,chart
        p.fillRect(x,y,a,b,theme_color('#18191b','surface'))
        p.setPen(theme_color('#323336','border'))
        for j in range(1,4):
            p.drawLine(x+a*j//4,y,x+a*j//4,y+b)
            p.drawLine(x,y+b*j//4,x+a,y+b*j//4)
        hist=(src.hist if rgb else src.gray_hist) if src else ()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for values,c in zip(hist,['#ef6469','#6ad29b','#559bea'] if rgb else ['#bbc1cc']):
            points=QPolygonF([QPointF(x,y+b)]+[QPointF(x+a*j/(len(values)-1),y+b*(1-min(1,(v/max(1,hist.max()))**.5))) for j,v in enumerate(values)]+[QPointF(x+a,y+b)])
            p.setPen(theme_color(c))
            p.setBrush(QColor('#60'+c[1:]))
            p.drawPolygon(points)
        p.setPen(theme_color('#a3a5a9'))
        for j,t in enumerate(['0','64','128','192','255']):p.drawText(x+j*(a-18)//4,y+b+14,tr(t))
        if src and info:
            baseline=h-info//2+5
            p.drawText(x,baseline,p.fontMetrics().elidedText(str(src.profile_label),Qt.TextElideMode.ElideRight,w-80))
            p.drawText(w-47,baseline,tr(f'{src.bits} 位'))


class CaptionButton(QToolButton):
    """Window controls share the menu row, including at fractional display scales."""
    def __init__(self,host,parent,action,tip,callback):
        super().__init__(parent)
        self.host=host
        self.action=action
        self.setObjectName('window_'+action)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedWidth(46)
        from PyQt6.QtWidgets import QSizePolicy
        self.setSizePolicy(QSizePolicy.Policy.Fixed,QSizePolicy.Policy.Expanding)
        self.setAccessibleName(tip)
        self.setToolTip(tip)
        self.clicked.connect(lambda checked=False:callback())
        parent.layout().addWidget(self)

    def paintEvent(self,event):
        p=QPainter(self)
        highlighted=self.underMouse() or self.isDown()
        closing=highlighted and self.action=='close'
        if highlighted:
            color=('#bd1927' if self.isDown() else '#c42b35') if closing else (
                '#47494c' if self.isDown() else '#353638')
            p.fillRect(self.rect(),QColor(color) if closing else theme_color(color,'surface'))
        ink='#ffffff' if self.underMouse() else '#d4d6da'
        p.setPen(QColor(ink) if closing else theme_color(ink))
        p.translate(self.width()//2,self.height()//2)
        if self.action=='close':
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.drawLine(-5,-5,5,5)
            p.drawLine(5,-5,-5,5)
        elif self.action=='minimize':p.drawLine(-5,0,5,0)
        elif self.host.isMaximized():
            p.drawRect(-5,-3,8,8)
            p.drawPolyline(QPolygonF([QPointF(-3,-3),QPointF(-3,-5),QPointF(5,-5),
                                      QPointF(5,3),QPointF(3,3)]))
        else:p.drawRect(-5,-5,10,10)


class Chrome:
    def init_dividers(self):
        # V2.1 uses inside borders. Keep these outside the native canvas HWND.
        self.dividers={}
        for edge in ('title','command','left','right','player','dual','tray','nav'):
            color={'title':'#0d0e10','nav':'#0e0f11'}.get(edge,SEAM)
            line=surface(edge+'Divider',color)
            line.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            line.setParent(self)
            self.dividers[edge]=line

    def chrome(self):
        photo=bool(self.canvas.file_path)
        wide=self.width()>=1800 and self.height()>=1000
        narrow=self.width()<1280
        font=self.font()
        font.setPixelSize(13)
        tool_metrics=QFontMetrics(font)
        font.setPixelSize(13 if wide else 12)
        mode_metrics=QFontMetrics(font)
        top=self.top=surface('top','#161719')
        self.menus=m=row(top,0,10)
        compact=self.width()<=860
        button(m,'' if compact else 'MeteorCraft',self.projects,self.windowIcon(),'MeteorCraft',kind='brand',size=25).setFixedSize(38 if compact else 128,28)
        for name,action in zip(['文件','编辑','视图','工作区','帮助'],[self.projects,self.edits,self.options,self.workspaces,getattr(self,'help_menu',self.help)]):
            if photo and name=='编辑':continue
            b=button(m,name,action)
            b.setFixedSize(max(12*len(name),b.fontMetrics().horizontalAdvance(b.text()))+(14 if narrow else 18),25)
        self.project=row(top)
        self.title_label=button(self.project,'工程',self.projects,'down',size=14)
        self.title_label.setStyleSheet('QToolButton{background:transparent;font-size:13px;font-weight:550} QToolButton:hover{background:#383a3d}')
        self.title_label.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.actions=a=row(top,0,13)
        if photo:
            button(a,'返回工程',self.return_to_project,'home','关闭只读查看并恢复工程').setObjectName('returnProject')
        else:
            self.tasks=button(a,'任务',self.jobs,'clock',size=14)
            self.tasks.setFixedSize(94 if self.task else 68,25)
            a.layout().addSpacing(7)
            separator(a)
            a.layout().addSpacing(7)
            self.back=button(a,'',self.undo,'undo','撤销  Ctrl+Z',size=17)
            self.back.setFixedSize(29,28)
            self.forward=button(a,'',partial(self.undo,True),'redo','重做  Ctrl+Y',size=17)
            self.forward.setFixedSize(29,28)
            a.layout().addSpacing(7)
            separator(a)
            a.layout().addSpacing(7)
            self.save_button=button(a,'保存工程',self.save_project,'save','保存工程  Ctrl+S',size=17)
            self.save_button.setFixedSize(90,28)
        self.caption=row(top,0)
        CaptionButton(self,self.caption,'minimize','最小化',self.showMinimized)
        self.max_button=CaptionButton(self,self.caption,'maximize','最大化',self.toggle_maximized)
        CaptionButton(self,self.caption,'close','关闭',self.close)
        self.sync_maximize()
        self.nav=surface('nav','#18191b')
        self.home=home=row(self.nav,3,10)
        button(home,'',self.projects,'home','工程管理')
        label(home,'只读 TIFF' if photo else self.project_name()[:18],'color:#aaaeb2;')
        self.settings=settings=row(self.nav,12,15)
        button(settings,'',self.help,'keyboard','快捷键  ?',size=19).setFixedSize(29,28)
        separator(settings,20)
        button(settings,'',getattr(self,'preferences_dialog',self.options),'gear','工作区设置',size=19).setFixedSize(29,28)
        self.pages=pages=row(self.nav,0)
        needs=self.needs()
        for i,glyph in enumerate(['media','pano','alpha','meteor','rocket']):
            b=button(pages,PAGES[i],partial(self.go,i),glyph,'返回工程 · '+PAGES[i] if photo else '',not photo and i==self.page,'nav',27 if wide else 22 if self.height()<=810 else 25,compact=self.height()<=720)
            b.setObjectName('workspace'+str(i))
            if self.width()<=1160 and b.text()=='Check and Export':
                b.setToolTip(b.text())
                b.setText('Export')
            if needs[i] and not photo:
                dot=QLabel(b)
                dot.setStyleSheet('background:#efb36d;border-radius:2px;')
                dot.resize(5,5)
                dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        self.command=bar=surface('command','#202123')
        self.start=l=row(bar,3 if narrow else 6,9)
        names=['素材箱','拼接信息','Hα 素材','合成图层','输出检查']
        left_on=self.show_left and not self.focused and (self.width()>1000 or self.small_left)
        right_on=self.show_right and not self.focused and (self.width()>1000 or not left_on)
        button(l,'照片列表' if photo else names[self.page],partial(self.toggle,'show_left'),'pool' if photo else ['pool','pano','alpha','stack','stack'][self.page],
               '切换左侧面板',left_on,'panel')
        button(l,'选择 TIFF' if photo else '导入素材',self.browse if photo else self.import_menu,'import','导入素材  Ctrl+I',kind='panel')
        self.end=r=row(bar,3 if narrow else 6,9)
        if photo:button(r,'照片信息',self.inspector,'meta','切换照片信息',right_on,'panel')
        else:
            button(r,'元数据',self.toggle_metadata,'meta','素材元数据',self.meta and right_on,'panel')
            button(r,'图层节点' if self.page==2 else '检查器',self.inspector,'nodes' if self.page==2 else 'inspect',
                   '切换右侧面板',right_on and not self.meta,'panel')
        for side in (l,r):
            side.layout().setContentsMargins(9,1,9,0)
            for b in side.findChildren(QToolButton):
                b.setIconSize(QSize(18,18))
                if compact:
                    b.setToolTip(b.text()+' · '+tr(b.toolTip()))
                    b.setText('')
                    b.setFixedSize(31,27)
                else:b.setFixedSize((39 if narrow else 45)+tool_metrics.horizontalAdvance(tr(b.text())),27)
            side.setStyleSheet('QToolButton{font-size:13px}')
        self.zoom_row=z=row(bar,6,9)
        self.zoom_label=button(z,'适应',self.zoom_menu,'down',size=12)
        self.zoom_label.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.zoom_label.setStyleSheet('QToolButton{padding:0;background:transparent} QToolButton:hover{background:#383a3d}')
        self.zoom_label.setFixedSize(52,28)
        separator(z)
        button(z,'',partial(self.toggle,'gridLines'),'guide','三分构图参考线  G',self.gridLines,size=17).setFixedSize(29,28)
        self.segments=seg=row(bar,0,2)
        seg.setObjectName('modeGroup')
        seg.setStyleSheet('#modeGroup{background:#151618;border-radius:5px} QToolButton{font-size:%dpx}'%(13 if wide else 12))
        if self.canvas.file_path:
            label(seg,'TIFF   /   只读查看','color:#bcc0c7;')
        else:
            for i,text in enumerate(MODES[self.page]):
                b=button(seg,text,partial(self.mode,i),active=i==self.visible_mode(),kind='seg')
                b.setObjectName('mode'+str(i))
                text_width=mode_metrics.horizontalAdvance(tr(text))
                b.setFixedSize(text_width+(20 if narrow else 30),23)
        self.tools=t=row(bar,3,9)
        if self.page==3 and not photo:button(t,'',partial(self.toggle,'mark'),'marker','定位标记',self.mark)
        button(t,'',partial(self.toggle,'show_tray'),'film','切换底部操作区',not self.show_tray)
        button(t,'',partial(self.toggle,'focused'),'collapse' if self.focused else 'expand','画布模式  F')
        for b in t.findChildren(QToolButton):
            b.setIconSize(QSize(17,17))
            b.setFixedSize(25 if narrow else 29,28)
        self.player_bar()
        self.sync_status()

    def player_bar(self):
        self.player=bar=surface('player','#242527')
        self.controls=c=row(bar,1,7)
        self.counter=n=row(bar,1)
        self.detail=detail=row(bar,1,12)
        p=self.page
        raw=p==3 and self.view[3] in (0,1) and not self.canvas.file_path
        self.dual=raw and self.view[3]==1
        def tool(parent,glyph,tip,fn,state=False):
            button(parent,'',fn,glyph,tip,state,size=17).setFixedSize(30,27)
        def toggle(parent,name,glyph,tip):
            tool(parent,glyph,tip,partial(self.toggle,name),getattr(self,name))
        if raw:
            tool(c,'fit','原图适应窗口',self.fit_raw)
            toggle(c,'rawMarks','marker','显示选区标记')
            toggle(c,'follow','link','自动定位候选')
        self.comp=s=row(bar,1,7) if self.dual else c
        if not raw or self.dual:
            tool(s,'fit','适应窗口  0',partial(self.set_zoom,0))
            if self.canvas.file_path:tool(s,'loupe','原像素  1',partial(self.set_zoom,100))
            elif p==0:tool(s,'pool','筛选当前用途',self.asset_filter)
            elif p==1:
                tool(s,'cover','照片范围',self.coverage,self.frames)
                toggle(s,'bearing','polar','拼接坐标系的相对方位与高度')
                tool(s,'loupe','原像素  1',partial(self.set_zoom,100))
            else:
                toggle(s,'wipe','wipe','划像对比底图')
                if p!=4:tool(s,'horizon','天空遮罩',self.ha_mask,self.mask)
                if p==2:tool(s,'cover','当前片覆盖区域',self.show_coverage,self.showArea)
                s.layout().addSpacing(5)
                separator(s)
                s.layout().addSpacing(5)
                tool(s,'pause' if self.blink.isActive() else 'eye','闪烁对比  B',self.toggle_blink,self.blink.isActive())
                if p==3:tool(s,'target','在合成图中定位流星',lambda:self.canvas.locate('result'))
        idx,total=self.index_total()
        if p==4 and not self.canvas.file_path:
            self.export_caption_label=label(n,self.export_caption(),'color:#a8aaad;')
        else:
            for delta,glyph,tip in [(-1000,'first','第一张'),(-1,'left','上一条  ←' if raw else '上一张  ←'),(1,'right','下一条  →' if raw else '下一张  →'),(1000,'last','最后一张')]:
                if self.dual and abs(delta)>1:continue
                if delta==1:self.index_label=label(n,f'{idx+1:02d} / {total:02d}' if idx>=0 else f'— / {total:02d}','font-family:Consolas;font-size:11px;padding:0 7px;')
                tool(n,glyph,tip,partial(self.advance,delta))
        info='只读检查' if self.canvas.file_path else self.image_caption()
        self.status_line=label(detail,info,'color:#b0b2b6;')
        self.status_line.setMaximumWidth(230)

    def arrange(self):
        if not hasattr(self,'left'):return
        w,h=self.width(),self.height()
        big=w>=1680 and h>=950
        top,cmd,nav,play=(38,44,66,39) if big else (30,36,48,34) if h<=720 else (32,37,53,34) if h<=810 else (36,41,61,39)
        tray=clamp(round(h*.15),148,179) if h>=876 else 145 if h>740 else 134
        if self.focused:nav=0
        if not self.show_tray or self.focused:tray=0
        left_css=max(224,min(304,w*.176)) if w>=1280 else 210 if w>1000 else 234
        right_css=max(292,min(362,w*.217)) if w>=1280 else 272 if w>1000 else 282
        left,right=round(left_css),round(right_css)
        # Chrome resolves the flexible centre track before rounding. Give
        # the inspector the fractional remainder so all columns still add up.
        if self.show_left and self.show_right:
            right=w-left-round(w-left_css-right_css)
        if not self.show_left or self.focused or (w<=1000 and not self.small_left):left=0
        if not self.show_right or self.focused or (w<=1000 and left):right=0
        grip=self.page==2 and bool(right) and w>1000 and not self.meta and not self.canvas.file_path
        self.max_node_width=max(272,min(640,int(w*.42),w-left-510))
        if grip and self.ha_width is not None:right=clamp(self.ha_width,272,self.max_node_width)
        width=w-left-right
        y=top+cmd
        height=h-y-nav-tray
        self.workspace_height=height
        def place(widget,x,y,a,b,show=True):
            visible=bool(show and a>0 and b>0)
            if visible:widget.setGeometry(int(x),int(y),int(a),int(b))
            widget.setVisible(visible)
        def bar(item,x,extent,height,anchor=0,minimum=0):
            size=item.sizeHint().width()
            place(item,x+(extent-size)*anchor/2,0,size,height,extent>=max(size,minimum))
        place(self.top,0,0,w,top)
        bar(self.menus,0,w,top)
        controls=3*46
        place(self.caption,w-controls,0,controls,top)
        bar(self.actions,0,w-controls,top,2)
        room=min(w//2-self.menus.width(),w//2-controls-self.actions.width())-6
        bar(self.project,w//2-room,2*room,top,1)
        place(self.command,0,top,w,cmd)
        cmd-=2  # exclude the command seam from vertical centering
        left_controls=left or (0 if self.focused else 210)
        right_controls=right or (0 if self.focused else 210)
        if not self.focused:
            left_controls=max(left_controls,self.start.sizeHint().width())
            right_controls=max(right_controls,self.end.sizeHint().width())
        if w<=1000 and not self.focused:
            left_controls=self.start.sizeHint().width()
            right_controls=self.end.sizeHint().width()
        bar(self.start,0,left_controls,cmd)
        bar(self.end,w-right_controls,right_controls,cmd,2)
        # Keep modes centred over the canvas until a side group would overlap.
        size=self.segments.sizeHint().width()
        low=left_controls+self.zoom_row.sizeHint().width()
        high=w-right_controls-self.tools.sizeHint().width()-size
        centre=left+(width-size)//2
        if low<=high:centre=clamp(centre,low,high)
        else:centre=clamp(centre,left_controls,w-right_controls-size)
        bar(self.segments,centre,size,cmd)
        self.segments.setGeometry(self.segments.x(),(cmd-27+1)//2,self.segments.width(),27)
        bar(self.zoom_row,left_controls,centre-left_controls,cmd)
        bar(self.tools,centre+size,w-right_controls-centre-size,cmd,2)
        title=30 if height<=540 else 39 if big else 35
        info=0 if height<=475 or h<=720 else 26 if height<=540 else 36 if big else 31
        chart=clamp(round(height*.29)-72,54,165)
        self.scope.metrics=(title,info,chart)
        scope=title+info+chart+(25 if height<=540 else 34) if not self.canvas.file_path else 0
        place(self.left,0,y,left-2,height-scope)
        place(self.scope,0,y+height-scope,left-2,scope)
        place(self.right,w-right+2,y,right-2,height)
        place(self.grip,w-right-5,y,12,height,grip)
        place(self.canvas,left,y,width,height-play,not self.grid)
        if self.grid:place(self.grid,left,y,width,height-play)
        place(self.player,left,y+height-play,width,play)
        count=self.counter.sizeHint().width()
        bar(self.controls,0,width//2-count if self.dual else (width-count)//2,play)
        bar(self.counter,0,width//2-8 if self.dual else width,play,2 if self.dual else 1)
        if self.dual:bar(self.comp,width//2,width//2,play)
        bar(self.detail,0,width,play,2,655 if self.dual else 440)
        place(self.tray,0,h-nav-tray,w,tray)
        place(self.nav,0,h-nav,w,nav)
        nw=clamp(round(w*.081),86,138)
        for b in self.pages.findChildren(QToolButton):
            b.setFixedSize(nw,max(1,nav-2))
            for dot in b.findChildren(QLabel):dot.move(nw//2+17,6)
        place(self.pages,(w-nw*5)//2,2,nw*5,nav-2)
        self.pages.layout().activate()
        bar(self.home,0,self.pages.x(),nav)
        bar(self.settings,0,w,nav,2)
        def divider(edge,x,y,a,b,show=True):
            line=self.dividers[edge]
            place(line,x,y,a,b,show)
            if show:line.raise_()
        divider('title',0,top-1,w,1)
        divider('command',0,y-2,w,2)
        divider('left',left-2,y,2,height,left>0)
        divider('right',w-right,y,2,height,right>0)
        divider('player',left,y+height-play,width,1)
        divider('dual',left+width//2,y+height-play+1,2,play-1,self.dual)
        divider('tray',0,h-nav-tray,w,2,tray>0)
        divider('nav',0,h-nav,w,2,nav>0)
        if grip:self.grip.raise_()
