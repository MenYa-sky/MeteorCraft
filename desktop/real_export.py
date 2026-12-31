"""V2.1 delivery inspector and filmstrip driven by actual project layers."""
from localization import tr
from pathlib import Path
from functools import partial
from PyQt6.QtCore import Qt,QUrl,QSize
from PyQt6.QtGui import QDesktopServices,QPixmap
from PyQt6.QtWidgets import (QFileDialog,QSizePolicy,QSpinBox,QToolButton)
import meteor as ui
import export_plan as pano_export
from controls import inspector_tabs,footer,CheckBox,ComboBox,field
from delivery import dimensions, check_signature
from processing import STORE,ROLES,classification_block



def panorama_caption(doc):
    if pano_export.delivery_source(doc):
        settings = pano_export.options(doc)
        fmt = settings["format"]
        codec = "   ·   LZW" if fmt == "tiff" else ""
        return f"{pano_export.FORMATS[fmt]}   ·   {settings['bits']} 位{codec}"
    return None


def panorama_result(doc):
    return pano_export.result(doc)


def publish_panorama(h):
    if not pano_export.delivery_source(h.doc):
        return False
    if h.task:
        return True
    destination = h.destination or STORE / "exports"
    work = getattr(h, "_panorama_work_parent", None) or destination
    h.submit("pano_export", options=pano_export.options(h.doc), delivery=True, work_parent=str(work),
             output_parent=str(destination), destination=str(destination))
    return True


def size_text(h):
    w,t=dimensions(h.doc)
    return f'{w} × {t}' if w else '—'


def metadata(h):
    box,col=ui._container()
    col.addWidget(ui._bar('元数据',ui._tool(h,'close','返回检查器',h.toggle_metadata)))
    scroll=ui._scroll_area()
    detail,body=ui._body()
    p=h.current
    if h.page==0:
        import real_source
        p=real_source.selected_asset(h)
    elif h.page==4 or (h.page==1 and h.view[1]!=1):
        path=h.canvas.images.get('file')
        p=next((v for v in [h.doc[k] for k in ('base','ha','merge','pano','detail')]+
                [(h.doc['merge'] or {}).get(k) for k in ('layer','mask')]+[(h.doc['sky'] or {}).get('tiff')]
                if v and str(path)==v['path']),None)
    if p:
        body.addWidget(ui._note(Path(p['path']).name,ui.TEXT))
        for name,value in [('用途',ROLES.get(p.get('role'),'工程图层')),('格式','TIFF'),
                ('像素尺寸',f"{p['width']} × {p['height']}"),('位深',f"{p['bits']} 位"),
                ('通道',str(p['channels'])),('色彩空间',p['icc']),('方向',str(p['orientation'])),
                ('文件大小',f"{p['stamp'][1]/1048576:.2f} MiB")]:
            body.addWidget(ui._info(name,str(value)))
        body.addWidget(ui._note(p['path']))
    else:body.addWidget(ui._note('尚未选择照片'))
    body.addStretch()
    scroll.setWidget(detail)
    col.addWidget(scroll,1)
    col.addWidget(ui._button(h,'返回图层节点' if h.page==2 else '返回检查器',h.toggle_metadata,'inspect'))
    return box


def ha_delivery_models(h, *, for_selection=False):
    doc = h.doc
    if (doc.get('base') or {}).get('origin') != 'external' or doc.get('ha'):
        return None
    if not for_selection and 'separateHa' not in doc['output']['include']:
        return None
    controller = getattr(h,'_ha_live',None)
    if controller is None:
        return None
    from ha_registration import model_key
    from processing import selected
    cache = controller.cache()
    keys = [model_key(doc,row) for row in selected(doc,'ha')]
    if not keys or any(key not in cache or not cache[key].get('model') for key in keys):
        return None
    return {key:{field:cache[key][field] for field in ('model_key','model','ratio')} for key in keys}


def current_check(doc,ha_models=None):
    record = doc.get('export_check')
    if record and record.get('signature') == check_signature(doc,ha_models):
        return record
    return None


def checked_ranges(doc,ha_models=None):
    record = current_check(doc,ha_models)
    return record['ranges'] if record is not None else None


def check_range(h):
    if h.task:
        return
    h.mode(3)
    if h.doc['base']:
        h.submit('export_check')
    else:
        h.notice('请先采用底图')


def issue(row, candidate):
    if row is None:
        return '待检查'
    skipped = row.get('skipped')
    if skipped:
        return {'outside':'画布外 · 已跳过','blocked':'天空遮罩外 · 已跳过',
                'empty':'无有效像素 · 已跳过','no_signal':'无流星信号 · 已跳过',
                'invalid':'投影异常 · 已跳过',
                'source_sky':'原片天空范围待核对'}.get(skipped,'已跳过')
    status = row.get('canvas_status')
    projection = candidate.get('projection',{})
    if status == 'inside' and (projection.get('sky_warning') or projection.get('warning')):
        return '落点待核对'
    return {'inside':'画布内','clipped':'触及边界','outside':'画布外'}.get(status,'待核对')


class OutputStrip:
    page=4
    def __init__(self,h):
        self.h=h
        self.items=h.tracks_for_output()
        self.report=current_check(h.doc,ha_delivery_models(h))
        ranges = self.report['ranges'] if self.report is not None else []
        self.ranges={r['id']:r for r in ranges}
        self.sel=[0,0,0]
        self.data=dict(states=[1]*len(self.items),polys={},clipOK=False)
        self._meteor_scroll=h.__dict__.setdefault('_output_scroll',{})
    def __getattr__(self,k):return getattr(self.h,k)
    @property
    def thumbnail_width(self):return self.h.thumbnail_width
    @thumbnail_width.setter
    def thumbnail_width(self,v):self.h.thumbnail_width=v
    @property
    def onlyIssues(self):return self.h.onlyIssues
    @onlyIssues.setter
    def onlyIssues(self,v):self.h.onlyIssues=v
    def kept(self):return range(len(self.items))
    def report_row(self,i):
        photo,candidate=self.items[i]
        return self.ranges.get(photo['id']+'/'+candidate['id'])
    def issue(self,i):
        row = self.report_row(i)
        if self.report is not None and row is None and not ({'layerOnly','meteors'} & set(self.h.doc['output']['include'])):
            return '未选流星输出'
        return issue(row,self.items[i][1])
    def output_ids(self):
        flagged,inside=[],[]
        for i in self.kept():
            (inside if self.issue(i)=='画布内' else flagged).append(i)
        return flagged if self.onlyIssues else flagged+inside
    def thumb(self,g,i,w,t,mode):
        from real_meteor import _ReviewEntry,_track_thumbnail
        p,c=self.items[i]
        return _track_thumbnail(_ReviewEntry(i,p,0,c),w,t)
    def track(self,i):
        poly=self.items[i][1]['polygon']
        return (*poly[0],*poly[len(poly)//2])
    def locate_issue(self,i):
        self.h.currentIssue=i
        self.h.mode(3)
        self.h.canvas.reset('file')
        self.h.canvas.locate('file')
    def go(self,page):
        i=self.h.currentIssue
        if 0<=i<len(self.items):
            p,c=self.items[i]
            self.h.review(p['id'],c['id'])
        else:self.h.go(page)


def advance(h,delta):
    s=OutputStrip(h)
    ids=s.output_ids()
    if not ids:return
    i=ids.index(h.currentIssue) if h.currentIssue in ids else -1
    s.locate_issue(ids[max(0,min(len(ids)-1,i+delta))])


def _left(h,strip):
    doc=h.doc
    box,col=ui._container()
    col.addWidget(ui._bar('交付概览'))
    content,body=ui._body(14,16,16,16) if h.height()>875 else ui._body(9)
    count=sum(strip.issue(i) not in ('画布内','未选流星输出') for i in strip.kept())
    range_status = ('—' if not strip.items else '待检查' if strip.report is None else
                    f'{count} 个待核对' if count else '未选流星输出'
                    if not ({'layerOnly','meteors'} & set(doc['output']['include'])) else '无异常')
    for title,text in [('输出画布',size_text(h)),('启用选区',f'{len(strip.items)} 个'),
                       ('范围边界',range_status),
                       ('待审候选',str(sum(c['state']==0 for p in doc['photos'] if p['enabled']
                                        and p['role']=='meteor' and not classification_block(p)
                                        for c in p['candidates'])))]:
        info = ui._info(title,text)
        if title == '输出画布':
            h._panorama_size_label = info.layout().itemAt(2).widget()
        body.addWidget(info)
    if doc['merge'] and 'visible_pixels' in doc['merge']:
        body.addWidget(ui._info('非零透明度',f"{doc['merge']['visible_pixels']:,} px"))
    body.addWidget(ui._button(h,'检查输出范围',partial(check_range,h),'target'))
    col.addWidget(content)
    col.addWidget(ui._bar('预览图层',ui._tool(h,'eye','显示所有图层',partial(h.mode,2))))
    for title,key,index in [('流星层','merge',1),('Hα 叠加','ha',6),('全景底图','base',0)]:
        row=doc[key]
        if key=='base' and not row:row=pano_export.delivery_source(doc)
        line,layout=ui._container(False,(12,6,8,6),9)
        preview=ui._label('')
        preview.setFixedSize(72,42)
        image=(row or {}).get('thumb')
        source=strip.items[0][0] if key=='merge' and strip.items else None
        if source:image=source.get('thumb')
        if source and not image:
            from thumbnails import Deferred,bind
            bind(preview,Deferred(source,lambda p:p.scaled(72,42,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)))
        elif image:preview.setPixmap(QPixmap(image).scaled(72,42,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
        else:
            from theme import set_label_icon
            set_label_icon(preview,h.icon('stack',18,ui.MUTED),18)
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setStyleSheet('background:#17181a')
        layout.addWidget(preview)
        label=title+'\n'+(f"{row['bits']} 位 TIFF" if row else '尚未生成')
        b=ui._button(h,label,partial(h.mode,index),style=ui.PLAIN+'QPushButton{text-align:left;}',height=44)
        b.setEnabled(bool(row))
        layout.addWidget(b,1)
        eye=ui._tool(h,'eye' if row and h.view[4] in (index,2,3) else 'blind','切换图层预览',partial(h.mode,2 if h.view[4]==index else index))
        eye.setEnabled(bool(row))
        layout.addWidget(eye)
        col.addWidget(line)
    col.addStretch()
    scroll=ui._scroll_area()
    scroll.setWidget(box)
    return scroll


def _change(h,**opts):
    if h.task:return
    h.checkpoint()
    h.doc['output'].update(opts)
    h.doc['export']=None
    h.refresh()


def _settings(h,column):
    d=h.doc
    opt=d['output']
    panorama = pano_export.delivery_source(d)
    widget,buttons=ui._container(False,(5,10,5,10),2) if h.height()<=810 else ui._container(False,(10,10,10,10),4)
    def preset(i):
        if i==4:
            h._meteor_sections['outputContents']=True
            _change(h,preset=4,include=[k for k in opt['include'] if available(k)])
            return
        include=[k for k,flag in zip(ui.OUTPUT_KEYS,ui.PRESETS[i][2]) if flag]
        if i==0:include+=['rgbHa','sky']
        if i==pano_export.PRESET:
            h._meteor_sections['panoramaSpec']=True
            if hasattr(h,'view'):h.view[4]=0
        _change(h,include=include,preset=i)
    for i,(name,icon,_) in enumerate(ui.PRESETS):
        b=QToolButton()
        short=('Full','Pano','Meteors','Hα','Custom')
        b.setText(name if tr(name)==name else short[i])
        b.setToolTip(tr(name))
        b.setAccessibleName(tr(name))
        b.setIcon(h.icon(icon,15,ui.ACCENT if opt['preset']==i else ui.MUTED))
        b.setIconSize(QSize(15,15))
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        b.setFixedHeight(56)
        b.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        b.setStyleSheet('QToolButton{font-size:11px;padding:0;background:#191a1c;border:1px solid #38393b;}'
                        'QToolButton:checked{background:#373236;border-color:#f0715f;} QToolButton:hover{background:#37383c;}')
        b.setCheckable(True)
        b.setChecked(opt['preset']==i)
        b.clicked.connect(lambda _,i=i:preset(i))
        buttons.addWidget(b,1)
    column.addWidget(widget)
    large=h.width()>=1680 and h.height()>=950
    box,body=ui._body(13,19,14,17) if large else ui._body(12,19)
    if panorama:
        from export_ui import Settings
        Settings(h, box, body, panorama, Path.home()/'Pictures')
        column.addWidget(ui._section(h, 'panoramaSpec', '全景高级设置', box))
    else:
        for label,choices,current,callback in [
             ('颜色位深',['TIFF · 16 位','TIFF · 8 位'],int(d['bits']==8),lambda i:h.depth((16,8)[i])),
             ('输出比例',['25%','50%','100%','自定义宽度'],opt['scale'],lambda i:_change(h,scale=i))]:
            picker=ComboBox()
            picker.setAccessibleName(label)
            picker.setFixedHeight(28)
            picker.addItems(choices)
            picker.setCurrentIndex(current)
            picker.currentIndexChanged.connect(callback)
            body.addWidget(field(label,picker))
        if opt['scale']==3:
            width=QSpinBox()
            width.setRange(2,500000)
            width.setValue(opt['width'] or dimensions(d)[0] or width.minimum())
            width.setKeyboardTracking(False)
            width.setAccessibleName('输出宽度')
            width.valueChanged.connect(lambda value:_change(h,width=value))
            body.addWidget(field('宽度',width))
        body.addWidget(ui._info('实际尺寸',size_text(h)))
        body.addWidget(ui._info('压缩','LZW'))
        if ('meteors' in opt['include'] and d['merge']
                and d['merge'].get('method') in (None,'relative','icrs')):
            background = CheckBox('匹配流星背景')
            background.setChecked(opt.get('background',True))
            background.setToolTip('在选区外采样背景。只调整流星色值，保留位置和透明度。')
            background.toggled.connect(lambda value:_change(h,background=value))
            body.addWidget(background)
        from output_preview import supported, current
        if supported(d):
            label = '重新生成输出校样' if current(h) else '更新输出校样'
            body.addWidget(ui._button(h,label,partial(h.submit,'output_preview'),'eye',
                                      tooltip='按当前输出设置重算底图、流星层和合成图，长边最多约 1536 像素。范围检查按最终尺寸单独执行。'))
        if opt['preset'] == pano_export.PRESET and (d.get('base') or {}).get('origin') == 'external':
            body.addWidget(ui._note('外部底图沿用 TIFF 输出。全景高级设置适用于可从原片重算的拼接。'))
        column.addWidget(ui._section(h,'outputSpec','输出规格',box))
    box,body=ui._body(13,19,14,17) if large else ui._body(10,19)
    def toggle(key,value):
        flags={k for k in opt['include'] if available(k)}
        if key=='layerOnly':flags={'layerOnly'} if value else {'meteors'}
        elif value:flags.add(key)
        else:flags.discard(key)
        _change(h,preset=4,include=sorted(flags))
    def available(key):
        if key=='sky':return bool(d['sky'] and d['sky']['confirmed'])
        if key == 'separateHa':return bool(d['ha'] or ha_delivery_models(h,for_selection=True))
        if key in ('rgbHa','merge'):return bool(d['ha'])
        if key in ('layerOnly','meteors'):return bool(d['merge'])
        return True
    for key,title in [('layerOnly','仅导出天球流星层与蒙版'),('base','独立全景底图'),
                      ('meteors','流星透明层与合成图'),('merge','单通道 Hα 合并 TIFF'),
                      ('separateHa','各片独立对齐 Hα TIFF'),('rgbHa','Hα 合成 RGB TIFF'),('sky','天空遮罩 TIFF')]:
        if key!='layerOnly' and 'layerOnly' in opt['include']:continue
        if key=='sky' and not (d['sky'] and d['sky']['confirmed']):continue
        check=CheckBox(title)
        check.setMinimumHeight(20)
        check.setChecked(key in opt['include'] and available(key))
        check.setEnabled(available(key) or (key=='layerOnly' and key in opt['include']))
        check.toggled.connect(partial(toggle,key))
        body.addWidget(check)
    column.addWidget(ui._section(h,'outputContents','输出内容',box))
    box,body=ui._body(10,19)
    def folder():
        dest=QFileDialog.getExistingDirectory(h,tr('选择输出位置'),str(h.destination or Path.home()/'Pictures'))
        if dest:
            h.destination=Path(dest)
            h.refresh()
    target=h.destination or Path.home()/'Pictures'
    body.addWidget(ui._button(h,(target.parent.name+' / '+target.name if h.destination else tr('选择输出位置')),folder,'folder',tooltip=str(target)))
    record = panorama_result(d) if panorama else d['export']
    h._panorama_previous = None
    if record:
        path = record['directory']
        previous, files = ui._container()
        def open_delivery():
            if not path or not Path(path).is_dir():
                open_button.setEnabled(False)
                h.notice('输出目录不存在或不可用')
            elif not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
                h.notice('无法打开输出目录')
        open_button=ui._button(h,'打开输出目录',open_delivery,'folder')
        if not path or not Path(path).is_dir():
            open_button.setEnabled(False)
            open_button.setToolTip(tr('输出目录不存在或不可用'))
        files.addWidget(open_button)
        for item in record['files']:
            files.addWidget(ui._info(item['path'],str(item['bits'])+' 位'))
        body.addWidget(previous)
        if panorama:
            h._panorama_previous = previous
    column.addWidget(ui._section(h,'outputTarget','输出位置',box))


def _right(h,strip):
    panel,layout=ui._container()
    entries=(('输出设置','sliders'),('范围检查','target'))
    layout.addWidget(inspector_tabs(h,entries,h.panel,lambda i:check_range(h) if i else h.mode(2)))
    scroll=ui._scroll_area()
    box,col=ui._container()
    if not h.panel:_settings(h,col)
    else:
        col.addWidget(ui._bar('启用选区',str(len(strip.items))))
        if strip.report is None and h.doc['base']:
            col.addWidget(ui._note('正在检查当前输出范围' if h.task else '请检查当前输出设置下的范围'))
        if strip.report:
            for message in strip.report['diagnostics']:
                col.addWidget(ui._note(message,ui.AMBER))
        for i in strip.output_ids():
            p,c=strip.items[i]
            name=f"{i+1:02}  {Path(p['path']).name}   ·   {strip.issue(i)}"
            col.addWidget(ui._button(h,name,partial(strip.locate_issue,i),'target'))
            projection=c.get('projection',{})
            report_row=strip.report_row(i)
            warning=(report_row.get('warning') or projection.get('sky_warning') or projection.get('warning')
                     if report_row else None)
            if warning:col.addWidget(ui._note(warning,ui.AMBER))
        if strip.items:col.addWidget(ui._button(h,'返回流星审阅',partial(strip.go,3),'meteor'))
        else:col.addWidget(ui._note('暂无保留选区'))
    col.addStretch()
    scroll.setWidget(box)
    layout.addWidget(scroll,1)
    foot,row=ui._container(False,(16,12,16,12))
    footer(foot)
    btn=ui._button(h,'开始导出',h.publish,'rocket','#18191b',ui.ACCENT_BUTTON,32)
    btn.setEnabled(not h.task and bool(pano_export.delivery_source(h.doc) or
                                      (h.doc['base'] and h.doc['output']['include'])))
    row.addWidget(btn)
    layout.addWidget(foot)
    return panel


def build(h):
    strip=OutputStrip(h)
    ids=strip.output_ids()
    if h.currentIssue not in ids:h.currentIssue=ids[0] if ids and h.panel else -1
    tray=ui._bottom_panel(strip)
    h._meteor_last_strip=strip._meteor_last_strip
    h._meteor_last_selection=strip._meteor_last_selection
    return _left(h,strip),_right(h,strip),tray
