"""Status of the actual worker. Never infer a duration from elapsed time."""
from localization import tr
import hashlib,json,os,re,time,uuid
from pathlib import Path
from PyQt6.QtCore import Qt,QTimer
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (QDialog,QFrame,QVBoxLayout,QHBoxLayout,QLabel,
    QPushButton,QProgressBar,QListWidget)
from processing import STORE,WORK,JOBS,write_json

RECORDS=STORE/'tasks'
PERCENT=re.compile(r'(?<![\d.])(\d+(?:\.\d+)?)\s*[%％]')
COUNT=re.compile(r'(?<![\w./])(\d+)\s*/\s*(\d+)(?![\d/])')


def live_job(h):
    return getattr(getattr(h,'_ha_live',None),'job',None)


def live_status(h):
    job=live_job(h)
    if not job:return ''
    if job.cancelled:return '正在取消 Hα 预览'
    try:return json.loads((job.folder/'status.json').read_bytes())
    except (ValueError,OSError):return '正在准备星点配准' if getattr(job,'registration',False) else JOBS['ha_preview']


def percent(text):
    match=PERCENT.search(text)
    if match and float(match[1])<=100:return int(float(match[1]))
    match=COUNT.search(text)
    if match:
        n,total=map(int,match.groups())
        if 0<=n<=total and total:return int(100*n/total)


def details(status):
    # The header already displays the overall percentage.
    return re.sub(r'^\d+%\s*·\s*','',status)


def update_bar(bar,value):
    bar.setRange(0,0 if value is None else 100)
    if value is not None:bar.setValue(value)


def _project_key(path,guard):
    # Saved documents are replaced atomically. Bind the new file only after
    # successful publication; equal display names never imply shared history.
    path=Path(path).resolve()
    identity=hashlib.sha256(os.path.normcase(str(path)).encode()).hexdigest()
    if guard and guard.baseline:
        stat,digest=guard.baseline
        fingerprint=(*stat,digest.hex())
    else:
        from processing import file_identity
        fingerprint=tuple(file_identity(path))
    key=hashlib.sha256(repr((identity,fingerprint)).encode()).hexdigest()[:32]
    return RECORDS/'projects'/(identity+'.json'),key


def _by_file(guard):
    # Only a verified object on the same volume can inherit a renamed project's history.
    if not guard or not guard.baseline:return None
    stat,digest=guard.baseline
    if not stat[1]:return None
    key=hashlib.sha256(repr((*stat,digest.hex())).encode()).hexdigest()
    return RECORDS/'projects'/('object-'+key+'.json'),key


def project_scope(path=None,guard=None):
    if not path:return uuid.uuid4().hex
    try:index,key=_project_key(path,guard)
    except (OSError,RuntimeError):return uuid.uuid4().hex
    for item in ((index,key),_by_file(guard)):
        if item is None:continue
        try:
            binding=json.loads(item[0].read_bytes())
            if binding['file']==item[1] and re.fullmatch('[a-f0-9]{32}',binding['scope']):
                return binding['scope']
        except (OSError,ValueError,TypeError,KeyError):pass
    obj=_by_file(guard)
    return obj[1][:32] if obj else key


def saved(host,target,guard):
    if host.last_save and host.last_save!=target:
        host.task_scope=project_scope()
        # An in-flight job continues editing the new copy, not the original.
        for owner in (host,getattr(host,'classifier',None),getattr(host,'sky_worker',None),getattr(host,'_ha_live',None)):
            job=getattr(owner,'task' if owner is host else 'job',None)
            if job and hasattr(job,'task_scope'):
                job.task_scope=host.task_scope
                job.task_project=Path(target).stem
                record(host,job,'运行中',status=live_status(host) if job is live_job(host) else owner.status)
    try:
        index,key=_project_key(target,guard)
        index.parent.mkdir(parents=True,exist_ok=True)
        write_json(index,dict(file=key,scope=host.task_scope))
        obj=_by_file(guard)
        if obj:write_json(obj[0],dict(file=obj[1],scope=host.task_scope))
    except (OSError,RuntimeError) as exc:
        return str(exc)
    return ''


def record(host,job,state,*,status=None):
    try:
        if not hasattr(job,'task_scope'):
            job.task_scope=host.task_scope
            job.task_project=host.project_name()
        RECORDS.mkdir(parents=True,exist_ok=True)
        write_json(RECORDS/(job.id+'.json'),dict(id=job.id,kind=job.kind,time=job.started,
            state=state,scope=job.task_scope,project=job.task_project,status=host.status if status is None else status,process=job.process.pid if hasattr(job,"process") else None,
            seconds=round(time.time()-job.started,2),destination=str(getattr(job,"destination",""))))
    except OSError as error:host.notice('任务记录写入失败 · '+str(error))


def recent(scope=None):
    if not RECORDS.exists():return []
    rows=[]
    for f in RECORDS.glob('*.json'):
        try:
            r=json.loads(f.read_bytes())
            if not isinstance(r,dict) or (scope is not None and r.get('scope')!=scope):continue
            if (r['id']==f.stem and re.fullmatch('[a-f0-9]{32}',r['id']) and r['kind'] in JOBS
                    and isinstance(r['time'],(float,int)) and isinstance(r['seconds'],(float,int))
                    and all(isinstance(r[k],str) for k in ('project','status','state','destination'))):
                rows.append(r)
        except (KeyError,OSError,ValueError,TypeError):pass
    return sorted(rows,key=lambda r:r['time'],reverse=True)[:80]


def still_running(row):
    # A dead process may have an inaccessible or reused PID. Probe the
    # actual worker lock, released by Windows even on abnormal termination.
    if row['state']!='运行中':return False
    import msvcrt
    try:
        with (WORK/'compute.lock').open('r+b') as lock:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except FileNotFoundError:return False
    except OSError:return True
    return False


def resumable(row,doc):
    if row.get('kind')!='export' or row['state']=='完成':return
    folder=WORK/row['id']
    stage=STORE/'runs'/row['id']/'ready'
    try:
        if not stage.is_dir() or not (folder/'checkpoint.json').is_file() or still_running(row):return
        if (Path(row['destination'])/row['id']).exists():return
        request=json.loads((folder/'request.json').read_bytes())
        import project_resume as resume
        if not resume.has_progress(folder):return
        resume.unpublished(resume.lineage(WORK,row['id']))
        if resume.matches(folder,request['doc'],doc,(STORE/'runs').resolve()):
            return dict(request['args'],resume=row['id'],destination=row['destination'])
    except (ValueError,OSError,KeyError,AttributeError,IndexError,TypeError):return


def retryable(row,doc):
    """Replay only a matching local processing request. Never replay a save or publish."""
    if row['state'] not in ('失败','已取消') or row['kind'] not in {
            'detect','align','sphere','sphere_solve','stitch','render','adopt_preview','merge',
            'ha','sky','export_check','classify'}:
        return None
    try:
        request=json.loads((WORK/row['id']/'request.json').read_bytes())
        if request['kind']!=row['kind'] or request['doc']!=doc:return None
        args=request['args']
        if not isinstance(args,dict) or args.get('allow_reset') or any(
                k in args for k in ('path','destination','new_project','automatic')):return None
        return row['kind'],args
    except (ValueError,OSError,KeyError,TypeError):return None


BAR_STYLE=('QProgressBar {background:#131517;border:0;border-radius:3px}'
           'QProgressBar::chunk {background:#66c1a3;border-radius:3px}')


class Indicator(QFrame):
    def __init__(self,host):
        super().__init__(host)
        self.setObjectName('progressCard')
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        self.setStyleSheet('#progressCard {background:#26282b;border:1px solid #484b50;border-radius:5px}'
                           +BAR_STYLE)
        self.host=host
        layout=QVBoxLayout(self)
        layout.setContentsMargins(14,9,14,12)
        layout.setSpacing(7)
        top=QHBoxLayout()
        self.title=QLabel()
        top.addWidget(self.title,1)
        for text,callback in [('任务中心',host.jobs),('收起',self.hide),('取消',self.stop)]:
            button=QPushButton(text)
            button.clicked.connect(callback)
            top.addWidget(button)
        self.cancel=button
        layout.addLayout(top)
        self.label=QLabel()
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setMinimumWidth(0)
        self.bar=QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        layout.addWidget(self.label)
        layout.addWidget(self.bar)
        self.coarse=QLabel()
        self.coarse.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.coarse.hide()
        self.coarse_key=None
        layout.addWidget(self.coarse)
        self.resize(438,92)
        self.offset=self.custom=None

    def place(self):
        h=self.host
        p=self.custom
        bounds=h.canvas.geometry()
        x=p.x() if p else bounds.center().x()-self.width()//2
        y=p.y() if p else bounds.bottom()-self.height()-26
        self.move(max(0,min(x,h.width()-self.width())),max(0,min(y,h.height()-self.height())))
        self.raise_()

    def mousePressEvent(self,e):
        if e.button()==Qt.MouseButton.LeftButton:self.offset=e.position().toPoint()

    def mouseMoveEvent(self,e):
        if self.offset is not None:
            self.custom=self.host.mapFromGlobal(e.globalPosition().toPoint())-self.offset
            self.place()

    def mouseReleaseEvent(self,e):self.offset=None

    def stop(self):
        h=self.host
        if h.task:h.cancel()
        elif live_job(h):
            h._ha_live.failure=h._ha_live.submitted
            h._ha_live.pause()

    def refresh(self):
        h=self.host
        j=h.task or live_job(h)
        if not j:
            self.hide()
            return
        status=h.status if h.task else live_status(h)
        value=percent(status)
        elapsed=max(0,int(time.time()-j.started))
        title='Hα 配准' if getattr(j,'registration',False) else JOBS[j.kind]
        self.title.setText(tr(title+f'   {elapsed//60:02}:{elapsed%60:02}'+('' if value is None else f'   {value}%')))
        self.label.setToolTip(tr(status))
        self.label.setText(self.label.fontMetrics().elidedText(tr(details(status)),Qt.TextElideMode.ElideMiddle,self.width()-30))
        update_bar(self.bar,value)
        self.cancel.setEnabled(not j.cancelled)
        key=None
        if getattr(j,'registration',False) and not j.cancelled and h.page==2:
            from ha_registration import draft_key
            frame=j.folder/'coarse.png'
            try:
                if h._ha_live.submitted==draft_key(h.doc):
                    key=(frame,frame.stat().st_mtime_ns)
            except OSError:pass
        if key!=self.coarse_key:
            from PyQt6.QtGui import QPixmap
            self.coarse.clear()
            if key:
                pix=QPixmap(str(key[0]))
                if pix.isNull():key=None
                else:self.coarse.setPixmap(pix.scaled(398,148,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
            self.coarse_key=key
            self.coarse.setVisible(bool(key))
            self.resize(438,250 if key else 92)
        if key:self.title.setText(self.title.text()+tr(' · 粗配预览'))
        if self.isVisible():self.place()
        if j.kind in ('stitch','hugin') and not j.cancelled:
            path=j.folder/'composition.png'
            try:stamp=path.stat().st_mtime_ns
            except OSError:return
            if stamp!=self.stamp:
                frame=QImage(str(path))
                if not frame.isNull():
                    self.stamp=stamp
                    h.canvas.composition=frame
                    h.canvas.update()


def begin_registration(host,job):
    job.started=time.time()
    job.registration=True
    record(host,job,'运行中',status=live_status(host))
    if not hasattr(host,'indicator'):host.indicator=Indicator(host)
    host.indicator.refresh()
    if not getattr(host,'_task_center',False):
        host.indicator.place()
        host.indicator.show()


def begin(host):
    j=host.task
    if getattr(j,"metadata_only",False):j.presented=True
    else:j.started=time.time()
    record(host,j,'运行中')
    if not hasattr(host,'indicator'):host.indicator=Indicator(host)
    card=host.indicator
    card.stamp=None
    card.refresh()
    card.place()
    if not getattr(host,'_task_center',False):card.show()


def end(host,job):
    host.canvas.composition=None
    host.canvas.update()
    if hasattr(host,'indicator'):host.indicator.hide()
    if hasattr(job,'started') and getattr(job,'presented',True):record(host,job,'已取消' if job.cancelled else '失败' if host.last_error else '完成')


class TaskList(QListWidget):
    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton and not self.itemAt(event.position().toPoint()):
            self.clearSelection()
            self.setCurrentRow(-1)
            event.accept()
            return
        super().mousePressEvent(event)


def center(h):
    if getattr(h,'_task_center',False):return
    h._task_center=True
    if hasattr(h,'indicator'):h.indicator.hide()
    dlg=QDialog(h)
    dlg.setStyleSheet(BAR_STYLE)
    dlg.setWindowTitle('任务中心')
    dlg.resize(550,385)
    layout=QVBoxLayout(dlg)
    text=QLabel()
    text.setTextFormat(Qt.TextFormat.PlainText)
    text.setWordWrap(True)
    layout.addWidget(text)
    bar=QProgressBar()
    bar.setTextVisible(False)
    bar.setFixedHeight(6)
    layout.addWidget(bar)
    history=TaskList()
    history.setStyleSheet('QListWidget{background:#232426;color:#d7d9dc;border:0;outline:0}'
                          'QListWidget::item{min-height:26px;padding:0 6px;border-left:2px solid transparent}'
                          'QListWidget::item:selected{background:#424347;color:#ffffff;border-left-color:#ff604e}')
    layout.addWidget(history)
    buttons=QHBoxLayout()
    layout.addLayout(buttons)
    previous=object()
    bg=getattr(h,'classifier',None)
    sky=getattr(h,'sky_worker',None)
    def showing_background():
        i=history.currentRow()
        for worker in (sky,bg):
            if worker and worker.job and 0<=i<len(rows) and rows[i]['id']==worker.job.id:
                return worker
        if not h.task and not live_job(h):
            if sky and sky.job:return sky
            if bg and (bg.job or bg.pending):return bg
        return None
    def restore():
        dlg.accept()
        if h.task or getattr(live_job(h),'registration',False):
            h.indicator.refresh();h.indicator.show();h.indicator.place()
    def retry():
        i=history.currentRow()
        if not 0<=i<len(rows) or h.task:return
        request=retryable(rows[i],h.doc)
        if request:
            dlg.accept()
            h.submit(request[0],**request[1])
        elif h.retry and getattr(h,'retry_id',None)==rows[i]['id']:
            dlg.accept()
            h.retry()
    def resume():
        i=history.currentRow()
        if i<0 or h.task:return
        kwargs=resumable(rows[i],h.doc)
        if kwargs:
            dlg.accept()
            h.submit('export',**kwargs)
    def action(title,fn):
        button=QPushButton(title)
        buttons.addWidget(button)
        button.clicked.connect(fn)
        return button
    expand=action('显示进度',restore)
    def stop():
        worker=showing_background()
        if worker:worker.cancel()
        elif h.task:h.cancel()
        elif live_job(h):
            controller=h._ha_live
            controller.failure=controller.submitted
            controller.pause()
    cancel=action('取消任务',stop)
    def report():
        from PyQt6.QtWidgets import QPlainTextEdit
        i=history.currentRow()
        if i<0:return
        row=rows[i]
        view=QDialog(dlg)
        view.setWindowTitle(JOBS[row['kind']]+' · 处理记录')
        view.resize(640,390)
        field=QPlainTextEdit()
        field.setReadOnly(True)
        try:
            with (WORK/row['id']/'run.log').open('rb') as f:
                f.seek(max(0,f.seek(0,2)-128000))
                details=f.read().decode('utf8','replace')
        except OSError:details=''
        field.setPlainText(row['status']+'\n\n'+details)
        QVBoxLayout(view).addWidget(field)
        view.exec()
        view.deleteLater()
    inspect=action('查看记录',report)
    history.itemDoubleClicked.connect(lambda _:report())
    again=action('重试',retry)
    proceed=action('继续导出',resume)
    action('关闭',dlg.reject)
    rows=[]
    waiting=False
    def selected(i):
        nonlocal waiting
        row=rows[i] if 0<=i<len(rows) else None
        inspect.setEnabled(row is not None)
        idle=bool(row and not h.task and not live_job(h) and not (sky and sky.job and row['kind']=='sky'))
        waiting=idle and row['kind']=='export' and still_running(row)
        available=idle and bool(resumable(row,h.doc))
        blocked=idle and row['kind']=='export' and row['state']!='完成' and (WORK/row['id']/'checkpoint.json').is_file()
        proceed.setVisible(bool(available or blocked))
        proceed.setEnabled(bool(available))
        reason='后台任务仍在计算，请稍候' if waiting else '工程、原片或导出设置不匹配，或检查点不可用，请重新导出'
        proceed.setToolTip('' if available else tr(reason))
        again.setVisible(idle and bool((h.retry and getattr(h,'retry_id',None)==row['id'])
                                      or retryable(row,h.doc)))
    history.currentRowChanged.connect(selected)
    def tick():
        nonlocal previous
        active=h.task or live_job(h)
        background=bg.job if bg else None
        mask=sky.job if sky else None
        key=(active,background,mask,h.task_scope)
        if key!=previous:
            previous=key
            history.clear()
            rows[:]=recent(h.task_scope)
            for row in rows:row['project']=h.project_name()
            for r in rows:
                state=r['state']
                if r['kind']=='export' and state!='完成' and not (h.task and r['id']==h.task.id):
                    from project_resume import committed_target
                    folder=WORK/r['id']
                    target=committed_target(folder)
                    if target or (folder/'published.json').is_file():
                        r['state']='完成'
                        state='已交付'
                        if target:r['status']='已核对交付目录 · '+str(target)
                    else:
                        try:
                            temp=json.loads((folder/'request.json').read_bytes()).get('delivery_root')
                            if temp and Path(temp).is_dir():
                                r['status']+='\n上次交付暂存已保留 · '+temp
                        except (ValueError,OSError,AttributeError,TypeError):pass
                if state=='运行中' and not any(j and r['id']==j.id for j in (h.task,live_job(h),background,mask)):state='未完成'
                date=time.strftime('%m-%d %H:%M',time.localtime(r['time']))
                history.addItem(tr(f"{date}   {r['project']}   ·   {JOBS[r['kind']]}   {state}   {r['seconds']:.1f} s"))
                history.item(history.count()-1).setToolTip(r['status'])
            selected(-1)
            current=active or mask or background
            history.setCurrentRow(next((i for i,r in enumerate(rows)
                                        if current and getattr(current,'id',None)==r['id']),-1))
        for worker in (bg,sky):
            if not worker or not worker.job:continue
            for i,r in enumerate(rows):
                if r['id']==worker.job.id:
                    r.update(status=worker.status,seconds=max(0,time.time()-worker.job.started))
                    item=history.item(i)
                    title=tr(JOBS[worker.job.kind])
                    item.setText(f"{r['project']}   ·   {title}   {r['seconds']:.1f} s   "+tr(worker.status))
                    item.setToolTip(tr(worker.status))
                    break
        status=h.status if h.task else live_status(h)
        registration=getattr(active,'registration',False)
        if h.task or registration:
            for i,r in enumerate(rows):
                if r['id']!=active.id:continue
                r.update(status=status,seconds=max(0,time.time()-active.started))
                item=history.item(i)
                date=time.strftime('%m-%d %H:%M',time.localtime(r['time']))
                item.setText(tr(f"{date}   {r['project']}   ·   ")+h.indicator.title.text())
                item.setToolTip(tr(status))
                break
        if waiting and not still_running(rows[history.currentRow()]):selected(history.currentRow())
        text.setText(tr((JOBS[h.task.kind if h.task else 'ha_preview']+'   ·   '+status) if active else h.project_name() if rows else '暂无任务'))
        if h.task or registration:text.setText(h.indicator.title.text()+'   ·   '+tr(details(status)))
        worker=showing_background()
        cancel.setText(tr(('取消遮罩生成' if worker is sky else '取消分类') if worker else '取消任务'))
        if worker:
            title='后台天空遮罩' if worker is sky else '后台分类'
            text.setText(tr(title)+'   ·   '+tr(worker.status))
            bar.show()
            update_bar(bar,percent(worker.status))
            expand.hide()
            cancel.show()
            cancel.setEnabled(True)
            return
        bar.setVisible(bool(active))
        if active:update_bar(bar,percent(status))
        expand.setVisible(bool(h.task or registration))
        cancel.setVisible(bool(active))
        cancel.setEnabled(bool(active and not active.cancelled))
    timer=QTimer(dlg)
    timer.timeout.connect(tick)
    tick()
    timer.start(200)
    dlg.exec()
    h._task_center=False
    timer.stop()
    dlg.deleteLater()
