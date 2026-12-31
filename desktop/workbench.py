"""Real processing session sharing the V2.1 desktop frame and D3D11 display."""
from localization import tr,choose_item
from copy import deepcopy
from functools import partial
from pathlib import Path
import uuid
import preferences,project_session,task_center,meteor_edit
from meteor_guard import checked_polygon,manual_pending

from main import StudioFrame
from PyQt6.QtCore import QUrl,QEvent,QThread,Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QWidget,QMessageBox,QFileDialog,QComboBox,
    QAbstractSlider,QLineEdit,QAbstractSpinBox)
from art import MODES
from chrome import K
from processing import ROOT,STORE,JOBS,ROLES,Job,fresh,save,restore,changed,selected
from processing_view import ProcessingView
from drop_import import DropImport
from viewport import clamp


class ProjectSave(QThread):
    """Only the immutable-at-dispatch snapshot is visible to the file writer."""
    def __init__(self,window,target):
        super().__init__(window)
        self.data=deepcopy(window.doc)
        self.target=target
        self.new_file=not target.exists()
        self.recovery=window.recovery_path if window.recovery_lock else None
        self.held=getattr(window,'project_guard',None)
        self.guard=None
        self.error=''

    def run(self):
        try:
            self.target.parent.mkdir(parents=True,exist_ok=True)
            self.guard=(self.held if self.held and self.held.path==self.target
                        else project_session.project_lock(self.target))
            if self.new_file and self.guard.baseline is not None:
                raise ValueError('保存位置已被其他程序占用，请另存')
            if self.recovery:
                import json,project_recovery
                snapshot=json.dumps(self.data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')
                self.guard.before_publish=lambda path,signature:project_recovery.saving(self.recovery,path,signature,snapshot)
            try:
                save(self.data,path=self.target,guard=self.guard)
            finally:
                self.guard.before_publish=None
        except Exception as exc:
            self.error=str(exc) or type(exc).__name__
            if self.guard and self.guard is not self.held:self.guard.close()


class ProcessingWindow(DropImport,StudioFrame):
    processing=True
    saving=None
    viewport_type=ProcessingView
    def init_state(self):
        super().init_state()
        from background_classification import Classifier
        if not hasattr(self,'classifier'):
            self.classifier=Classifier(self)
            from background_sky import SkyPreparation
            self.sky_worker=SkyPreparation(self)
        self.setAcceptDrops(True)
        self.doc=fresh()
        self.show_uncertain=False
        # Preferences belong to this window, not to the document being opened.
        if not hasattr(self,'preferences'):
            self.preferences=preferences.read()
        self.hide_names=not self.preferences['show_names']
        self.gridLines=self.preferences['guides']
        if hasattr(self,'scope'):self.scope.rgb=not self.preferences['luminance']
        project_session.init(self)
        self.saved_doc=deepcopy(self.doc)
        self.page=0
        self.view=[0,0,3,1,2]
        self.indices=[0]*5
        self.candidate=0
        self.status='请导入底图照片，或直接选择外部底图'
        self.retry=None
        self.last_save=None
        self.last_error=''
        self.pair_start=None
        self.snap_pairs=True
        self.brush_width=36
        self.sky_brush=False
        self.meteor_layers=[True,True,True]
        self.pano_source_preference=None
        self.source_adopt_page=self.source_relink=None
        self.source_pano_import=False
        self.source_grid_y=self.source_reel_x=0
        self.preset=None
        self.destination=None
        self.last_compatibility_path=None
        self._meteor_sections={}
        self._meteor_scroll={}
        self._output_scroll={}
        self.task_scope=task_center.project_scope()
        self.pano_last_click=(-1,0.)
        self.source_inspector_y=self.pano_inspector_y=self.pano_reel_x=0
        self.source_search_cursor=None
        self._ha_graph_scroll=0
        self.ha_layer=None
        self.source_closed={'source_hugin','source_crop','source_highres'}
        self.source_frame_identity=None
        self.source_left_y=self.pano_left_y=0
        self._meteor_last_strip=self._meteor_last_selection=None

    @property
    def asset_rows(self):
        return getattr(self.task,'preview_rows',self.doc['photos'])

    @property
    def rows(self):
        if self.page==0:return self.asset_rows
        roles=[None,('pano','base'),('ha',),('meteor',),None][self.page]
        return [p for p in self.doc['photos'] if not roles or p['role'] in roles]

    @property
    def current(self):
        rows=self.rows
        if rows:return rows[min(len(rows)-1,self.indices[self.page])]

    def needs(self):
        import real_export
        d=self.doc
        return [bool(d['issues']),bool(selected(d,'pano') and not d['pano']),
                bool(selected(d,'ha') and not d['ha']),
                any(c['state']==0 for p in selected(d,'meteor') for c in p['candidates']),
                bool(d['base'] and not (d['export'] or real_export.panorama_result(d)))]

    def sync_photo(self):
        if self.canvas.file_path:super().sync_photo()
        self.scope.update()
        self.canvas.update()

    def project_name(self):
        return self.last_save.stem if self.last_save else (self.doc.get('package') or {}).get('name') or '未命名工程'

    def sync_status(self):
        if self.canvas.file_path:
            self.title_label.setText(tr(f'TIFF  ·  {len(self.files)} 张照片'))
            self.setWindowTitle(tr('MeteorCraft   1.4.0   ·   TIFF 只读查看'))
            return
        draft=self.canvas.panorama.changing
        dirty=draft or self.doc!=self.saved_doc
        self.save_button.setEnabled(not self.saving)
        self.save_button.setText(tr('保存中…' if self.saving else '保存工程'))
        name=self.project_name()
        if not self.last_save and not (self.doc.get('package') or {}).get('name'):name=tr(name)
        self.title_label.setProperty('literalText',True)
        self.title_label.setText(name[:24]+('  •' if dirty else ''))
        if self.drop_active:self.title_label.setText(tr('松开以选择照片用途'))
        elif self.grid and self.toast:self.title_label.setText(tr(self.toast))
        self.setWindowTitle('MeteorCraft  1.4.0  ·  '+name+(' *' if dirty else ''))
        self.back.setEnabled(bool((draft or self.undo_stack) and not self.task))
        self.forward.setEnabled(bool(self.redo_stack and not self.task and not draft))
        value=task_center.percent(self.status) if self.task else None
        self.tasks.setText(tr('任务' if not self.task else '任务  ···' if value is None else f'任务  {value}%'))
        self.tasks.setToolTip(tr(self.status))
        if not self.task and self.sky_worker.job:
            self.tasks.setToolTip(tr('正在后台生成天空遮罩'))
        if not self.task and self.classifier.pending:
            # The V2.1 task button stays compact. Full counts are in the tooltip and task center.
            self.tasks.setText(tr('任务'))
            self.tasks.setToolTip(tr('后台分类')+'  '+self.classifier.status)
        if not self.task and task_center.live_job(self):
            self.tasks.setText(tr('任务 ···'))
            self.tasks.setToolTip(tr(task_center.live_status(self)))
        detail=tr(self.status if self.task or self.last_error else self.image_caption())
        self.status_line.setText(self.status_line.fontMetrics().elidedText(
            detail,Qt.TextElideMode.ElideRight,self.status_line.maximumWidth()))
        self.status_line.setToolTip(detail)

    def visible_mode(self):
        p,i=self.page,self.view[self.page]
        return i if i<len(MODES[p]) else [0,0,0,1,2][p]

    def image_caption(self):
        if self.page==4:
            import real_export
            return '输出 '+real_export.size_text(self)
        if self.page==3 and self.view[3]==1:
            return f"保留 {len(self.tracks_for_output())} 条"
        path=self.canvas.images.get(self.canvas.keys()[-1])
        if not path:return ''
        for key in ('base','merge','ha','pano','detail'):
            row=self.doc[key]
            if row and str(path)==row['path']:return f"{row['width']} × {row['height']}"
        return path.name[:26]

    def export_caption(self):
        import real_export
        return real_export.panorama_caption(self.doc) or f"TIFF   ·   {self.doc['bits']} 位   ·   LZW"

    def index_total(self):
        if self.canvas.file_path:return super().index_total()
        if self.page==4:return self.currentIssue,len(self.tracks_for_output())
        if self.page==3:
            import real_meteor
            return real_meteor.index_total(self)
        order=self.order()
        i=self.indices[self.page]
        return (order.index(i) if i in order else -1,len(order))

    def order(self):
        if self.page==0:
            import real_source
            return real_source.asset_indices(self)
        return list(range(len(self.rows)))

    def asset_filter(self):
        import real_source
        real_source.asset_filter(self)

    def tracks_for_output(self):
        return [(p,c) for p in selected(self.doc,'meteor')
                for c in p['candidates'] if c['state']==1]

    def release_project(self,keep=None):
        project_session.retire(self)
        old=getattr(self,'project_guard',None)
        if old and old is not keep:old.close()
        self.project_guard=keep

    def replace_document(self,doc,path=None,*,guard=None):
        self.sky_worker.cancel(quiet=True)
        preferences.remember_page(self)
        self.classifier.cancel(closing=True)
        self.import_selection=None
        if self.canvas.file_path:self.canvas.leave_file()
        self.stop_tools()
        import real_alpha
        real_alpha.reset(self)
        self.output_proof=None
        self.canvas.clear_document()
        self.release_project(guard)
        self.init_state()
        self.doc=doc
        self.saved_doc=deepcopy(doc) if path else fresh()
        self.import_summary=doc.get('import_summary','')
        self.asset_batch=set()
        self.asset_anchor=None
        self.classifier.resume()
        self.last_save=path
        if path:self.task_scope=task_center.project_scope(path,guard)
        self.history.clear()
        self.small_left=False
        self.status=('已恢复 · '+path.name) if path else '导入 TIFF 素材开始'
        self.refresh()

    def checkpoint(self):
        self.last_error=""
        self.retry=None
        self.undo_stack=(self.undo_stack+[deepcopy(self.doc)])[-30:]
        self.redo_stack.clear()

    def undo(self,redo=False):
        if manual_pending(self):return
        if self.canvas.panorama.changing:
            if not redo:self.canvas.panorama.discard()
            return
        source,dest=(self.redo_stack,self.undo_stack) if redo else (self.undo_stack,self.redo_stack)
        if self.task or not source:return
        dest.append(self.doc)
        self.doc=source.pop()
        # Background results follow immutable inputs across the edit timeline.
        from background_sky import binding
        if self.sky_worker.job and self.sky_worker.target!=binding(self.doc):
            self.sky_worker.cancel(quiet=True)
        self.classifier.resume()
        project_session.snapshot(self)
        self.last_error=""
        self.retry=None
        self.stop_tools()
        self.status='已重做' if redo else '已撤销，已导出的文件仍保留'
        self.refresh()

    def save_project(self,name=None,*,path=None):
        if manual_pending(self):return
        if self.saving:
            self.notice('正在保存工程，请稍候')
            return
        controller = getattr(self.canvas, 'panorama', None)
        if controller and controller.changing:
            if not self.task:
                controller.commit()
            if self.task and self.task.kind == 'frame':
                self.task.frame_save = (name, path)
                return
            if controller.changing:
                self.notice('请等待构图更新后保存')
                return
        if self.task:return
        import processing
        held=getattr(self,'project_guard',None)
        if not held and not path and not name:
            return self.save_as()
        try:
            target=Path(path).resolve() if path else (held.path if held and not name else processing.project_path(name))
        except (OSError,ValueError,RuntimeError) as exc:
            self.notice('保存失败 · '+str(exc))
            return
        self.saving=ProjectSave(self,target)
        self.saving.finished.connect(self._save_finished)
        self.saving.start()
        self.sync_status()

    def _save_finished(self):
        job,self.saving=self.saving,None
        job.deleteLater()
        if job.error:
            self.notice('保存失败 · '+job.error)
            self.sync_status()
            return
        # Keep edits made after Ctrl+S dirty, including changes made by undo.
        hashes={tuple(row['stamp']):row['sha256'] for row in job.data['photos'] if row.get('sha256')}
        for row in self.doc['photos']:
            digest=hashes.get(tuple(row['stamp']))
            if digest:row.setdefault('sha256',digest)
        self.saved_doc=job.data
        binding_error=task_center.saved(self,job.target,job.guard)
        self.last_save=job.target
        if self.doc==self.saved_doc:
            self.release_project(job.guard)
        else:
            if job.held and job.held is not job.guard:job.held.close()
            self.project_guard=job.guard
            self.recovery_record=None
            project_session.snapshot(self)
        message='已保存工程 · '+str(self.last_save)
        if binding_error:message+=' · 任务历史关联失败 · '+binding_error
        if not self.task:self.status=message
        self.notice(message)
        self.sync_status()

    def save_as(self):
        if self.saving:self.notice('正在保存工程，请稍候');return
        if manual_pending(self):return
        if self.task:return
        start=self.last_save.parent if self.last_save else Path.home()/'Documents'
        path,_=QFileDialog.getSaveFileName(self,tr('工程另存为'),str(start/(self.project_name()+'.mcproj')),
                                           'MeteorCraft 工程 (*.mcproj)')
        if path:
            if not path.lower().endswith('.mcproj'):path+='.mcproj'
            self.save_project(path=path)

    def new_processing(self):
        if self.task or not self.confirm_leave():return
        self.replace_document(fresh())

    def from_inspection(self):
        if not self.canvas.file_path or self.task:return
        role,ok=choose_item(self,'新建工程','此组照片的用途',list(ROLES.values()),0,False)
        if not ok or not self.confirm_leave():return
        paths=self.files if role!=ROLES['base'] else [self.canvas.file_path]
        self.return_to_project()
        self.submit('scan',role=next(k for k,v in ROLES.items() if v==role),paths=list(map(str,paths)),new_project=True)

    def open_slot(self,path=None):
        if self.task:return False
        if not isinstance(path,(str,Path)):
            path,_=QFileDialog.getOpenFileName(self,tr('打开工程'),str(Path.home()/'Documents'),
                'MeteorCraft 工程 (*.json *.mcproj);;本机工程 (*.json);;1.3.1 工程 (*.mcproj)')
        else:path=str(path)
        if not path or not self.confirm_leave():return False
        try:
            from processing import is_portable_project
            if Path(path).suffix.lower()=='.mcproj' and not is_portable_project(Path(path)):
                if self.canvas.file_path:self.return_to_project()
                self.submit('import_copy',path=path)
                return bool(self.task)
            self.load_copy(Path(path))
        except (ValueError,OSError,KeyError,TypeError,AttributeError,IndexError,OverflowError) as exc:
            QMessageBox.warning(self,'无法打开工程',str(exc))
            return False
        return True

    def load_copy(self,path):
        if self.saving:raise ValueError('正在保存工程，请稍候')
        path=Path(path).resolve()
        old=getattr(self,'project_guard',None)
        guard=None
        if path.suffix.lower()=='.mcproj':
            guard=old if old and old.path==path else project_session.project_lock(path)
        try:
            doc=restore(path,relink=lambda data:project_session.repair(self,data))
            if guard:guard.check(path)
            self.replace_document(doc,path,guard=guard)
            project_session.bind_source(self,path,guard)
            page=preferences.window_settings().value(preferences.page_key(path))
            if str(page) in ('1','2','3','4'):self.go(int(page))
        except Exception:
            if guard and guard is not old:guard.close()
            raise

    def confirm_leave(self):
        if manual_pending(self):return False
        if self.saving:
            self.notice('正在保存工程，请稍候')
            return False
        if self.task:
            self.notice('请先取消或等待当前任务完成')
            return False
        if self.saved_doc==self.doc and not self.canvas.points and not self.canvas.panorama.changing:return True
        buttons=QMessageBox.StandardButton
        answer=QMessageBox.question(self,'处理工程','离开前保存当前工程？原片及已导出文件会保留。',
            buttons.Save|buttons.Discard|buttons.Cancel,buttons.Save)
        if answer!=buttons.Save:return answer==buttons.Discard
        if self.canvas.points or self.canvas.panorama.changing:
            self.notice('请先完成或取消正在编辑的选区或构图')
            return False
        from PyQt6.QtCore import QEventLoop
        loop=QEventLoop()
        self.save_project()
        if not self.saving:return False
        self.saving.finished.connect(loop.quit)
        self.setEnabled(False)
        try:loop.exec()
        finally:self.setEnabled(True)
        return self.saving is None and self.doc==self.saved_doc

    def help_menu(self):
        from diagnostics_ui import about
        self.popup([('工作区快捷键\t?',self.help),('关于 MeteorCraft',partial(about,self))])

    def help(self):
        QMessageBox.information(self,'MeteorCraft 1.4.0 · 工作区快捷键',
            '只读导入正向 TIFF。先拼接并重算底图，或直接选择外部底图。\n'
            'Hα 可跳过。手工配准请从左到右标记至少八对分散同名星。\n'
            '全景请选择球面定位并核对天空遮罩。相对定位只适合同星场、近似平面的小范围。\n'
            '← / → 换片，A 保留，X 排除，U 待定，P 手工选区，右键撤点，Enter 闭合，Esc 退出工具。\n'
            'E 编辑流星落点和选区，S 切换配对吸附，Ctrl 拖动画面，J 查看任务。\n'
            'Hα 或流星页按 Shift+B 核验已对齐的原像素，B 切换对照。\n'
            'Ctrl 点击素材分类可组合筛选。Shift 点击检测启用片可强制重新检测。\n'
            '文件菜单可整理素材、分组、恢复副本。Ctrl+S 保存新的工程副本。导出始终新建独立目录。')

    def preferences_dialog(self):
        preferences.show(self)

    def manage_assets(self):
        from real_source import batch_ids
        project_session.manage(self,batch_ids(self) if self.page==0 else None)

    def projects(self):
        import real_source
        items=[('新建工程\tCtrl+N',self.new_processing),('打开工程…\tCtrl+O',self.open_slot)]
        if self.canvas.file_path:
            items+=[('用这组照片新建工程…',self.from_inspection),('选择 TIFF…',self.browse),('返回工程',self.return_to_project)]
        else:
            items+=[('导入素材…\tCtrl+I',self.import_menu),('整理素材…',self.manage_assets),
                    ('恢复未保存工程…',partial(project_session.recover,self)),('',None),('保存工程\tCtrl+S',self.save_project),
                    ('另存为…\tCtrl+Shift+S',self.save_as),
                    ('另存为 1.3.1 工程副本…',self.save_legacy_copy),
                    ('',None),('只读检查 TIFF…',self.browse),*self.resume_item()]
            if getattr(self,'import_summary',''):
                items.append(('最近导入记录…',lambda:QMessageBox.information(self,'最近导入记录',self.import_summary)))
            if self.doc['pano'] and self.page==1 and not self.task:
                items.append(('导出全景图…',partial(real_source._export_pano,self)))
        output=(self.doc.get('package') or {}).get('output')
        if output:
            folder=(getattr(self,'last_compatibility_path',None) or Path(output['path'])).parent
            items.append(('显示 1.3.1 工程副本所在目录',lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))))
        self.popup(items+[('',None),('退出',self.close)])

    def pick_project(self):
        if self.task:return
        path,_=QFileDialog.getOpenFileName(self,tr('只读导入 1.3.1 工程'),'','MeteorCraft (*.mcproj)')
        if path and self.confirm_leave():self.submit('import_copy',path=path)

    def stop_tools(self):
        self.region_edit=False
        self.pair_start=None
        self.toast=''
        self.dismiss.stop()
        meteor_edit.cancel(self)
        super().stop_tools()

    def import_menu(self):
        self.popup([('导入'+name+'…',partial(self.pick,role)) for role,name in ROLES.items()])

    def pick(self,role):
        folder=Path.home()/'Pictures'
        picker=QFileDialog.getOpenFileName if role=='base' else QFileDialog.getOpenFileNames
        paths,_=picker(self,tr('选择'+ROLES[role]),str(folder) if folder.exists() else '','TIFF (*.tif *.tiff)')
        if paths:self.submit('scan',role=role,paths=[paths] if role=='base' else paths)

    def jobs(self):
        if getattr(self,"_task_center",False):return
        if self.task and getattr(self.task,'metadata_only',False) and not self.task.presented:
            task_center.begin(self)
            return
        if self.task and self.indicator.isHidden():
            self.indicator.refresh()
            self.indicator.place()
            self.indicator.show()
            self.indicator.raise_()
            return
        task_center.center(self)

    def submit(self,kind,**args):
        if manual_pending(self):return
        if self.saving and (kind=='import_copy' or args.get('new_project')):
            self.notice('正在保存工程，请稍候')
            return
        if self.task:return
        controller=self.canvas.panorama
        if controller.changing and kind!='frame' and kind!='import_copy' and not args.get('new_project'):
            self.notice('请先确认构图或撤销调整')
            return
        if kind=='sky':
            if args=={'automatic':True}:
                project_session.auto_sky(self)
                return
            if not args and self.sky_worker.job:return
            self.sky_worker.cancel(quiet=True)
        self.show_drop(False)
        import real_alpha
        real_alpha.pause(self)
        project_session.snapshot(self)
        try:
            if kind=='scan' and args['role']!='base':
                from intake import Intake
                self.task=Intake(self.doc,paths=args['paths'],role=args['role'],new_project=args.get('new_project',False))
            else:
                document=args.pop('_document',self.doc)
                if kind in ('export','export_check'):
                    from real_export import ha_delivery_models
                    models=ha_delivery_models(self)
                    if models:args['ha_models']=models
                    elif args.get('ha_models'):
                        self.notice('Hα 配准已变化，请重新核验')
                        return
                self.task=Job(kind,document,**args)
        except OSError as exc:self.notice(str(exc));return
        self.task.submitted_args=args.copy()
        if kind=='frame':self.task.draft_revision=controller.revision
        if kind=='scan':
            self.task.before_scan=(self.indices[0],self.assetBin,self.query)
        if kind=='meteor_reproject':self.task.trajectory=getattr(self,'trajectory',None)
        self.retry_id=self.task.id
        if kind=='native_review':
            self.task.source_point=self.pair_start
        else:self.stop_tools()
        self.status=JOBS[kind]+'…'
        self.last_error=''
        self.retry={'export':self.publish,'import_copy':self.pick_project}.get(kind,partial(self.submit,kind,**args))
        if kind in ('frame','native_review'):self.retry=None
        if kind=='ha' and document is not self.doc:
            # A partial adoption must ask again using the current draft.
            from ha_live import adopt
            self.retry=partial(adopt,self)
        if getattr(self.task,'metadata_only',False):
            self.job_timer.start(15)
            return
        task_center.begin(self)
        self.job_timer.start(100)
        self.refresh()

    def cancel(self):
        if self.task:
            try:self.task.cancel()
            except OSError as exc:self.notice('无法通知后台任务 · '+str(exc));return
            self.status='取消中，等待当前单张计算退出'
            self.sync_status()

    def preview_scan(self,job):
        # View-only rows never enter the document, save files or undo history.
        import json
        if self.page!=0 or job.new_project or getattr(self,'source_relink',None) or self.canvas.file_path:return
        path=job.folder/'scan-preview.json'
        try:
            stamp=path.stat().st_mtime_ns
            if stamp==getattr(job,'preview_stamp',None):return
            preview=json.loads(path.read_bytes())
        except (OSError,ValueError):return
        job.preview_stamp=stamp
        incoming=set(preview['incoming'])
        if not incoming:return
        rows=preview['photos']
        if preview['analyzing']:
            for row in rows:
                if row['id'] in incoming and not row.get('classification_suggestion'):
                    row['_classifying']=True
        if not hasattr(job,'preview_rows'):
            self.indices[0]=next(i for i,r in enumerate(rows) if r['id'] in incoming)
            self.assetBin,self.query='all',''
        job.preview_rows=rows
        self.refresh()

    def run_task(self):
        if not self.task:return
        job=self.task
        try:
            result=job.finish()
            if result is None:
                if not job.cancelled:
                    self.status=job.progress()
                    if job.kind=='scan' and not getattr(job,'metadata_only',False):self.preview_scan(job)
                if getattr(job,'metadata_only',False) and not job.presented:
                    if not job.slow():return
                    task_center.begin(self)
                    self.job_timer.start(100)
                self.indicator.refresh()
                self.sync_status()
                return
            if job.kind=='native_review':
                from native_review import present
                self.status='原像素核验完成'
                task_center.end(self,job)
                self.task=self.retry=None
                self.job_timer.stop()
                self.refresh()
                present(self,job,result)
                return
            if job.kind=='frame' and self.canvas.panorama.revision!=job.draft_revision:
                raise ValueError('构图参数已变化，请重新确认')
            if job.kind=='ha' and result.get('_ha_partial'):
                from ha_live import remember_partial
                raise ValueError(remember_partial(self,result['_ha_partial']))
            if job.kind=='manual_relative':
                from pairs import review
                self.job_timer.stop()
                self.indicator.hide()
                if not review(self,result):
                    self.status='保留原有映射'
                    task_center.end(self,job)
                    self.retry=self.task=None
                    self.tool='pairs'
                    self.refresh()
                    return
            if job.kind=='import_copy' or job.new_project:
                self.replace_document(result)
                job.task_scope=self.task_scope
                job.task_project=self.project_name()
            elif job.kind=='output_preview':
                from delivery import check_signature
                proof=result['_output_proof']
                if proof['signature']!=check_signature(self.doc):
                    raise ValueError('输出参数已变更，请更新输出校样')
                self.output_proof=proof
                self.page=4
                available=proof.get("views",{"composite":proof})
                if {0:"base",1:"layer",2:"composite"}.get(self.view[4]) not in available:
                    self.view[4]=2 if "composite" in available else 1 if "layer" in available else 0
            elif job.kind=='export_check':
                self.doc['export_check']=result['export_check']
                if {**self.doc,'export_check':None}=={**self.saved_doc,'export_check':None}:
                    self.saved_doc=deepcopy(self.doc)
            else:
                self.checkpoint()
                self.doc=result
            if job.kind!='frame':
                self.panel=0
                self.stop_tools()
                self.meta=False
            self.status=JOBS[job.kind]+'完成'
            if job.kind=='export_check':
                self.page,self.panel,self.view[4]=4,1,3
                self.currentIssue=0
            if job.kind in ('import_copy','relink_copy') and result.get('issues'):
                self.status+=f" · {len(result['issues'])} 项需要核对 · "+result['issues'][0]['reason']
            if job.kind=='merge':
                self.status+=f" · 非零透明度 {result['merge']['visible_pixels']:,} 像素，请核对轨迹"
            if job.kind in ('export_check','merge','export'):
                skipped=sum(bool(r.get('skipped')) for r in result[job.kind].get('ranges',[]))
                if skipped:self.status+=f' · {skipped} 条无有效贡献，已跳过'
            if job.kind in ('sphere','meteor_reproject','manual_sphere','merge','export','sky'):
                reviews=[c.get('projection',{}) for r in selected(result,'meteor')
                         for c in r['candidates'] if c['state']!=2 and
                         (job.kind not in ('merge','export') or c['state']==1)]
                flagged=sum(bool(p.get('sky_warning') or p.get('warning')) for p in reviews)
                fixed=sum(p.get('check',{}).get('status')=='corrected' for p in reviews)
                if fixed:self.status+=f' · {fixed} 条局部校正'
                if flagged:self.status+=f' · {flagged} 条落点待核对'
            self.retry=None
            if job.kind=='scan':
                self.page=0
                self.import_summary=getattr(job,'summary',result.get('import_summary',''))
                if getattr(job,'metadata_only',False):
                    self.indices[0]=next((i for i,r in enumerate(self.rows) if r['id']==job.first),
                                         min(self.indices[0],max(0,len(self.rows)-1)))
                    self.source_reel_x=self.source_grid_y=0
                    self.import_selection=self.rows[self.indices[0]]['id'] if self.rows else None
                elif hasattr(job,'preview_rows'):
                    uid=job.preview_rows[self.indices[0]]['id'] if 0<=self.indices[0]<len(job.preview_rows) else None
                    del job.preview_rows
                    self.indices[0]=next((i for i,row in enumerate(self.rows) if row['id']==uid),0)
                else:self.indices[0]=max(0,len(self.rows)-1)
                if self.indices[0] not in self.order():
                    self.assetBin='all'
                    self.query=''
                    self.source_search_cursor=None
                if result['issues']:self.status=f"有 {len(result['issues'])} 张未导入 · "+result['issues'][0]['reason']
            if job.kind in ('stitch','hugin','render','ha','merge','export'):
                p,v={'stitch':(1,0),'hugin':(1,0),'render':(1,2),'ha':(2,3),'merge':(3,1),'export':(4,2)}[job.kind]
                self.page=p
                self.view[p]=v
            if job.kind in ('sky','tiles','import_copy','export_copy'):
                p,v={'sky':(3,3),'tiles':(1,3),'import_copy':(0,0),'export_copy':(0,0)}[job.kind]
                self.page=p
                self.view[p]=v
                self.meta=False
                if job.kind=='sky':
                    self.panel=1
                    self.status='白色为天空，黑色为地景 · 请复核后确认使用'
                    if job.editing_sky:self.tool='matte'
                if job.kind=='import_copy':
                    self.indices=[0]*5
                    self.view=[0,0,3,1,2]
            if job.kind=='pano_export':self.status='全景已导出 · '+result['pano_export']['directory']
            if job.kind in ('detect','align','sphere','manual_sphere','manual_relative'):
                self.page=3
                self.candidate=0
                self.view[3]=1
                from processing import classification_block
                rows=selected(result,'meteor')
                excluded=sum(bool(classification_block(p)) for p in rows)
                failed=sum('problem'in p and not classification_block(p) for p in rows)
                if job.kind=='detect':
                    errors=[p for p in rows if p.get('detection_error')]
                    if errors:self.status+=f" · {len(errors)} 张检测失败 · "+Path(errors[0]['path']).name+' · '+errors[0]['detection_error']
                if failed and job.kind!='detect':self.status=f'{failed} 张定位失败，详见检查器'
                if excluded:self.status+=f' · 已跳过 {excluded} 张地景或待确认素材'
        except (OSError,RuntimeError,ValueError) as exc:
            self.status=str(exc)
            self.last_error=str(exc)
            if job.kind=='meteor_reproject' and getattr(job,'trajectory',None):
                self.trajectory=job.trajectory
                if meteor_edit.draft(self):self.tool='trajectory'
                else:meteor_edit.cancel(self)
            if self.page in (2,3) and self.view[self.page]==4:self.tool='pairs'
        if hasattr(job,'preview_rows'):
            del job.preview_rows
            self.indices[0],self.assetBin,self.query=job.before_scan
        self.history.insert(0,self.status)
        task_center.end(self,job)
        self.task=None
        self.job_timer.stop()
        meteor_edit.finished(self,job.kind,not self.last_error)
        import real_source
        if (self.last_error and '底图几何无法安全迁移' in self.last_error
                and job.kind in ('render','adopt_preview','scan') and not job.submitted_args.get('allow_reset')):
            if QMessageBox.question(self,'底图变更',self.last_error+'\n是否放弃无法迁移的对齐与图层，使用新底图重新定位？',
                    QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes:
                self.submit(job.kind,**dict(job.submitted_args,allow_reset=True))
                return
        if self.last_error:real_source.task_failed(self)
        else:real_source.task_finished(self,job.kind)
        if job.kind=='frame' and not self.last_error and hasattr(job,'frame_save'):
            name,path=job.frame_save
            self.save_project(name,path=path)
        if job.kind=='export_copy' and not self.last_error:
            self.copy_result(result['package'],getattr(job,'legacy_target',None))
        if not self.last_error and getattr(job,'metadata_only',False):
            self.classifier.resume()
        self.notice('' if getattr(job,'metadata_only',False) and not self.last_error and not self.doc['issues'] else self.status)
        self.refresh()
        if job.kind=='export_check' and getattr(job,'publish_after',False) and not self.last_error:
            import real_export
            if real_export.current_check(self.doc,real_export.ha_delivery_models(self)):
                self.publish()
        if not self.last_error and (job.kind in ('render','adopt_preview') or
                (job.kind=='scan' and job.submitted_args.get('role')=='base' and not self.doc['issues'])):
            project_session.auto_sky(self)

    def save_legacy_copy(self):
        if self.task or self.saving:return
        start=self.last_save.parent if self.last_save else Path.home()/'Documents'
        name,_=QFileDialog.getSaveFileName(self,tr('另存为 1.3.1 工程副本…'),
                   str(start/(self.project_name()+'-1.3.1.mcproj')),'MeteorCraft (*.mcproj)')
        if not name:return
        if not name.lower().endswith('.mcproj'):name+='.mcproj'
        target=Path(name)
        if target.exists():
            self.notice('请为兼容副本选择新文件名，原文件已保留')
            return
        self.submit('export_copy',legacy_target=name)

    def copy_result(self,package,target=None):
        output=Path(package['output']['path'])
        if target:
            try:
                from project_package import publish_copy
                publish_copy(output,Path(target))
                output=Path(target)
                self.last_compatibility_path=output
            except (OSError,ValueError) as exc:
                self.notice('兼容副本未写入所选位置 · '+str(exc))
                QMessageBox.warning(self,tr('1.3.1 工程副本'),str(exc)+'\n'+str(output))
                return
        self.status='已另存 · '+str(output)
        notes=package.get('unsupported',[])
        if notes:
            from PyQt6.QtCore import Qt
            self.status+=f' · {len(notes)} 项兼容提示，请保留完整 1.4 工程'
            message=QMessageBox(self)
            message.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            message.setTextFormat(Qt.TextFormat.PlainText)
            message.setWindowTitle(tr('1.3.1 工程副本'))
            message.setText(tr('已另存兼容副本。请同时保存完整的 1.4 工程。')+'\n'+str(output))
            message.setInformativeText('\n'.join('• '+tr(note) for note in notes))
            message.open()
        self.history[0]=self.status

    def go(self,page):
        if manual_pending(self):return
        if self.page==2 and page!=2:
            import real_alpha
            real_alpha.pause(self)
        if self.canvas.file_path:self.return_to_project()
        self.stop_tools()
        self.meta=False
        self.page=page
        self.show_uncertain=False
        if page in (2,3):project_session.auto_sky(self)
        if page==2 and self.view[2]==3 and not (self.doc['ha'] or self.doc['base']) and self.current:
            self.view[2]=0
        self.panel=({3:1,4:2}.get(self.view[3],0) if page==3 else int(page==4 and self.view[4]==3))
        if page==1 and self.canvas.panorama.changing:self.panel,self.view[1]=1,0
        if page in (2,3) and self.view[page]==4:self.tool='pairs'
        self.candidate=0
        self.refresh()

    def mode(self,i):
        if manual_pending(self):return
        self.stop_tools()
        self.view[self.page]=i
        if self.page==3 and i in (3,4):self.panel=i-2
        if self.page==4:self.panel=int(i==3)
        if self.page in (2,3) and i>=3:self.meta=False
        if self.page in (2,3) and i==4:self.tool='pairs'
        self.refresh()

    def choose(self,index,*,batch=None):
        if manual_pending(self):return
        if not 0<=index<len(self.rows):return
        self.classifier.yield_to_user()
        self.stop_tools()
        if self.page==2:
            self.ha_layer=None
            if self.view[2]==1:self.view[2]=3 if self.doc['ha'] or self.doc['base'] else 0
        if self.page==0:
            sequence=self.order()
            if batch is None:
                self.asset_batch=set()
                self.asset_anchor=self.rows[index]['id']
            else:self.asset_batch=batch
            if index in sequence and self.indices[0] in sequence and index!=self.indices[0]:
                self.asset_direction=1 if sequence.index(index)>sequence.index(self.indices[0]) else -1
        self.indices[self.page]=index
        self.candidate=0
        if self.page==0:
            import real_source
            if real_source.switch_asset(self,index,sequence):return
        if self.page==1:self.view[1]=1
        if self.page in (2,3) and self.view[self.page]==4:self.tool='pairs'
        self.refresh()

    def advance(self,delta):
        if self.canvas.file_path:return super().advance(delta)
        if manual_pending(self):return
        if self.page==3:
            import real_meteor
            return real_meteor.advance(self,delta)
        if self.page==4:
            import real_export
            return real_export.advance(self,delta)
        i,n=self.index_total()
        if n:self.choose(self.order()[clamp(i+delta,0,n-1)])

    def edit(self,obj,key,value,level,checkpoint=True,rebuild=True):
        if self.task or obj.get(key)==value:return
        if self.canvas.panorama.changing and level in ('pano','pano_preview'):
            self.notice('请先确认构图或撤销调整')
            self.refresh()
            return
        if checkpoint:self.checkpoint()
        obj[key]=value
        changed(self.doc,level)
        self.status='参数已更新，请重新计算'
        if rebuild:self.refresh()
        else:
            self.update_images()
            self.sync_status()

    def enable(self):
        p=self.current
        if not p or self.task:return
        if p['role']!='base':self.edit(p,'enabled',not p['enabled'],'ha_draft' if p['role']=='ha' else p['role']);return
        if (self.doc['base'] or {}).get('stamp')==p['stamp']:return
        self.submit('scan',role='base',paths=[p['path']])

    def skip(self):
        if self.task:return
        # Skipping a workspace is navigation, never a destructive layer edit.
        self.go(3)

    def vote(self,state):
        import real_meteor
        return real_meteor.vote(self,state,lambda value:self.edit(self.current['candidates'][self.candidate],'state',value,'meteor'))

    def select_candidate(self,i):
        if manual_pending(self):return
        meteor_edit.cancel(self)
        self.candidate=i
        if self.follow:self.canvas.reset('file')
        self.refresh()

    def next_pending(self):
        import real_meteor
        real_meteor.next_pending(self)

    def reset_edges(self):
        if self.task or not self.current:return
        self.checkpoint()
        self.current.update(expansion=20,feather=12)
        changed(self.doc,'meteor')
        self.refresh()

    def manual(self,points):
        if self.task or not self.current:return
        try:polygon=checked_polygon(self.current,points)
        except ValueError as exc:
            self.notice(str(exc))
            return
        self.checkpoint()
        if getattr(self,'region_edit',False):
            self.sky_region(polygon)
            return
        rows=self.current['candidates']
        self.candidate=len(rows)
        rows.append(dict(id=uuid.uuid4().hex,polygon=polygon,state=1,manual=True))
        changed(self.doc,'meteor')
        self.stop_tools()
        self.refresh()

    def sky_region(self,polygon):
        row=self.current
        if polygon:
            row['calibration_sky_region']=dict(source_signature=list(row['stamp']),polygon_px=polygon)
        else:
            self.checkpoint()
            row.pop('calibration_sky_region',None)
        row.pop('alignment',None)
        row.pop('problem',None)
        for candidate in row['candidates']:
            for k in ('projection','validity','landing'):candidate.pop(k,None)
        changed(self.doc,'meteor')
        self.stop_tools()
        self.refresh()
        self.notice('原片天空范围已变更，请重新定位')

    def draw_sky_region(self):
        if not self.current or self.task or manual_pending(self):return
        self.stop_tools()
        self.view[3]=1
        self.tool='manual'
        self.region_edit=True
        self.mark=True
        self.refresh()
        self.notice('在左侧原片圈定可靠天空，Enter 确认后请重新定位，Esc 放弃')

    def manual_mode(self):
        if manual_pending(self):return
        if self.task or not self.current:return
        if self.tool:self.stop_tools()
        else:
            if self.view[3]>=2:self.view[3]=1
            self.tool='manual'
            self.notice('在原图上点击选点，Enter 闭合，右键撤点，Esc 退出')
        self.refresh()

    def eventFilter(self,obj,event):
        if event.type()==QEvent.Type.KeyPress and isinstance(obj,QWidget) and obj.window()==self:
            k=event.key()
            if not event.modifiers() and not isinstance(obj,(QAbstractSlider,QLineEdit,QAbstractSpinBox,QComboBox)):
                if self.canvas.file_path:return super().eventFilter(obj,event)
                if k==K.Key_J and not event.isAutoRepeat():self.jobs();return True
                if self.tool=='pairs' and k==K.Key_S and not event.isAutoRepeat():
                    self.snap_pairs=not self.snap_pairs
                    self.notice('星点吸附已开启' if self.snap_pairs else '星点吸附已关闭')
                    self.refresh()
                    return True
                if self.page==3 and not event.isAutoRepeat():
                    if k==K.Key_E:meteor_edit.start(self);return True
                    if self.tool=='trajectory' and k in (K.Key_Return,K.Key_Enter):
                        meteor_edit.apply(self)
                        return True
                if k==K.Key_M and self.page==3:
                    if manual_pending(self):return True
                    if not self.doc['sky']:self.mode(3);self.notice('请先生成或导入天空遮罩')
                    elif self.tool=='matte':self.stop_tools();self.refresh()
                    else:self.mode(3);self.brush(self.sky_brush)
                    return True
                if self.page==3 and self.view[3]>=3 and k in (K.Key_A,K.Key_X,K.Key_U,K.Key_N,K.Key_P):return False
                if self.page==3 and k==K.Key_P:self.manual_mode();return True
        return super().eventFilter(obj,event)

    def placeholder(self,key):
        return ['导入 TIFF 素材开始','选择底图照片并生成全景，或导入外部底图',
                '请采用底图并完成 Hα 配准与融合','导入流星原片，完成检测和定位','尚无对应图层'][self.page]

    def ha_tool(self,tool):
        if self.task or not self.doc['base'] or (tool=='sample' and not self.current):return
        active=self.tool==tool
        self.mode(1)
        if not active:
            self.tool=tool
            self.notice('拖动框选作用区域' if tool=='region' else '在覆盖范围内点击空天背景，右键撤点')

    def ha_register(self):
        import real_alpha
        real_alpha.register(self)

    def ha_mask(self):
        import real_alpha
        if not (real_alpha.mask_path(self) if self.page==2 else self.doc['sky']):
            self.notice('请先生成或导入遮罩')
            return
        if self.page==2 and self.view[2] not in (1,3):self.mode(1)
        self.toggle('mask')

    def show_coverage(self):
        if self.view[2] not in (1,3):self.mode(1)
        self.toggle('showArea')
        import real_alpha
        if self.showArea and not real_alpha.layer_info(self,self.current).get('outlines'):
            self.notice('请重新配准以生成当前片覆盖范围')

    def fit_raw(self):
        self.follow=False
        self.canvas.reset('file')
        self.refresh()

    def reset_layout(self):
        if manual_pending(self):return
        super().reset_layout()

    def toggle(self,name):
        if name in ('wipe','mask') and manual_pending(self):return
        if name=='bearing' and not self.bearing:
            import real_source
            preview=real_source.pano_preview(self)
            if not preview or not preview.get('angle_guides'):
                self.notice('请先生成带投影坐标的工程拼接预览')
                return
            self.mode(0)
        if name=='follow':self.canvas.reset('file')
        super().toggle(name)

    def toggle_blink(self):
        if manual_pending(self):return
        if not self.doc['base']:self.notice('请先采用底图');return
        if self.page in (2,3) and self.view[self.page]==0 and not self.blink.isActive():
            from native_review import blink
            blink(self)
            return
        super().toggle_blink()

    def escape(self):
        if not self.canvas.file_path and self.page in (2,3) and self.view[self.page]==4:
            self.mode(3 if self.page==2 else 1);return
        super().escape()

    def update_images(self):
        d=self.doc
        def path(row):return row['path'] if row and not row.get('offline') else None
        import real_source
        item=real_source.selected_asset(self) if self.page==0 else self.current
        original=path(item)
        base=path(d['base'])
        if self.page==4 and not base:
            from export_plan import delivery_source
            base=path(delivery_source(d))
        ha=path(d['ha'])
        layer=d['merge'] and path(d['merge']['layer'])
        mask=d['merge'] and path(d['merge']['mask'])
        merged=path(d['merge'])
        use_base,use_ha,use_layer=self.meteor_layers
        full=(ha if use_ha else None) or (base if use_base else None)
        if use_layer and merged:
            if not full:full=layer
            elif full==(ha or base):full=merged
            else:full=base
        i=self.view[self.page]
        sky=d['sky'] and path(d['sky']['tiff'])
        review=path((d['sky'] or {}).get('review_flags')) if self.show_uncertain else None
        pano=path(real_source.pano_preview(self)) if self.page==1 else None
        paths=[[(original,),(original,)],[(pano,),(original,),(base,),(path(d['detail']),)],
               [(original,),(base,),(d['ha'] and d['ha']['emission'],),(ha or base,),(original,base)],
               [(original,),(original,full),(full,),(base,review or sky),(original,base)],
               [(base,),(layer,),(merged or ha or base,),(merged or ha or base,),(sky,),(mask,),(ha,)]][self.page][i]
        if self.page==4 and i in (0,1,2,3):
            from output_preview import current
            if proof:=current(self):paths=(proof['path'],)
        if self.page==2:
            import real_alpha
            paths=real_alpha.canvas_paths(self,paths)
            sky=real_alpha.mask_path(self)
        index=self.indices[self.page]
        rows=self.rows
        sequence=self.order() if self.page==0 else range(len(rows))
        pos=sequence.index(index) if index in sequence else -1
        direction=getattr(self,'asset_direction',1) if self.page==0 else 1
        ahead=(pos+step*direction for step in (1,2,-1,3))
        order=tuple(Path(rows[sequence[j]]['path']) for j in ahead if pos>=0 and 0<=j<len(sequence) and not rows[sequence[j]].get('offline'))
        if self.page==0 and item and (getattr(self.task,'metadata_only',False) or item['id']==getattr(self,'import_selection',None)):
            order=()
        else:self.import_selection=None
        self.canvas.set_images(paths,order if paths[0]==original else (),
            item['stamp'] if original and paths[0]==original else None)
        self.canvas.compare_image(base,sky)
        self.canvas.panorama.sync()
        self.canvas.base_detail.sync()
        self.scope.update()

    def pair(self,key,point,native=False):
        if self.task or not self.current or not self.doc['base']:return
        if key=='file':
            self.pair_start=point
            self.notice('在右侧底图点击同一颗星')
        elif self.pair_start is not None:
            if native:
                self.submit('native_review',mode='snap',uid=self.current['id'],point=point)
                return
            self.checkpoint()
            self.current.setdefault('pairs',[]).append(dict(source=self.pair_start,target=point))
            self.pair_start=None
            self.toast=''
            if self.page==2:changed(self.doc,'ha_draft')
            self.refresh()
        else:self.notice('请先点击左侧原片')
        self.canvas.update()

    def remove_pair(self,all_points=False):
        if self.task or not self.current:return
        pairs=self.current.get('pairs',[])
        if pairs and (self.pair_start is None or all_points):
            self.checkpoint()
            self.current['pairs']=[] if all_points else pairs[:-1]
            if self.page==2:changed(self.doc,'ha_draft')
        self.pair_start=None
        self.toast=''
        self.refresh()

    def pick_sky(self):
        path,_=QFileDialog.getOpenFileName(self,tr('同尺寸灰度天空遮罩'),'','灰度图 (*.png *.tif *.tiff)')
        if path:self.submit('sky',path=path)

    def brush(self,sky):
        if manual_pending(self):return
        self.stop_tools()
        self.show_uncertain=False
        self.sky_brush=sky
        self.tool='matte'
        self.notice('在右侧遮罩上拖动，松开即保存一笔，Ctrl+Z 撤销')
        self.refresh()

    def detach_sky(self):
        if self.task or not self.doc['sky']:return
        self.checkpoint()
        changed(self.doc,'sky')
        self.doc['sky']=None
        self.show_uncertain=False
        from background_sky import binding
        self.auto_sky_stamp=binding(self.doc)
        for row in self.doc['photos']:
            for c in row['candidates']:
                projection=c.get('projection',{})
                projection.pop('sky_fraction',None)
                projection.pop('sky_warning',None)
        self.status='遮罩已停用，可撤销。球面合成需要确认天空遮罩。'
        self.last_error=''
        self.mode(1)

    def accept_sky(self):
        sky=self.doc['sky']
        if self.task or not sky:return
        if sky['coverage']<=0:self.notice('遮罩未保留天空，请先修订');return
        self.checkpoint()
        sky['confirmed']=True
        self.last_error=''
        if self.doc['merge'] and self.doc['merge'].get('sky_stamp')!=sky['stamp']:
            self.doc['merge']=None
        self.doc['export']=None
        self.status='已确认当前底图天空遮罩'
        self.stop_tools()
        self.refresh()

    def detail_at(self,x=.5,y=.5):
        pano=self.doc['pano']
        if self.task or not pano:return
        w,h=pano['native']
        if pano.get('grid'):
            pitch,dx,dy=pano['grid']
            x=((x*pano['width']-.5-dx)/pitch+.5)/w
            y=((y*pano['height']-.5-dy)/pitch+.5)/h
        l,t=clamp(round(x*w)-256,0,max(0,w-512)),clamp(round(y*h)-256,0,max(0,h-512))
        self.submit('tiles',boxes=[[l,t,min(w,l+512),min(h,t+512)]])

    def processing_panels(self):
        import real_source,real_alpha,real_meteor,real_export
        rows=self.rows
        self.indices[self.page]=clamp(self.indices[self.page],0,max(0,len(rows)-1))
        p=self.current
        self.candidate=min(self.candidate,max(0,len(p['candidates'])-1)) if p else 0
        panels=(real_source,real_source,real_alpha,real_meteor,real_export)[self.page].build(self)
        self.update_images()
        return panels

    def metadata(self):
        import real_export
        return real_export.metadata(self)

    def depth(self,bits):
        if self.task:return
        self.checkpoint()
        self.doc['bits']=bits
        self.doc['export']=None
        self.refresh()

    def review(self,uid,cid):
        if manual_pending(self):return
        self.go(3)
        self.filter=-1
        self.panel=0
        self.view[3]=1
        self.choose(next(i for i,p in enumerate(self.rows) if p['id']==uid))
        self.select_candidate(next(i for i,c in enumerate(self.current['candidates']) if c['id']==cid))

    def coverage(self):
        self.frames=not self.frames
        self.pano_pin=self.pano_hover=-1
        self.mode(0)

    def publish(self):
        import real_export
        if self.task:return
        if not self.destination:
            dest=QFileDialog.getExistingDirectory(self,tr('选择输出位置'),str(Path.home()/'Pictures'))
            if not dest:return
            self.destination=Path(dest)
        if real_export.publish_panorama(self):return
        report=real_export.current_check(self.doc,real_export.ha_delivery_models(self))
        if report is None:
            self.submit('export_check')
            if self.task:self.task.publish_after=True
            return
        if report['diagnostics']:
            self.mode(3)
            self.notice(' · '.join(report['diagnostics']))
            return
        clipped=[r for r in report['ranges'] if r.get('canvas_status')=='clipped' and not r.get('skipped')]
        if clipped:
            box=QMessageBox(self)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setWindowTitle('裁切确认')
            box.setText(f'有 {len(clipped)} 条保留选区超出底图，是否按底图边界裁切？')
            details='\n'.join(f"{r.get('source_name') or r.get('photo','')} · 选区 {r['id']}" for r in clipped)
            box.setInformativeText('\n'.join(details.splitlines()[:8]))
            if len(clipped)>8:box.setDetailedText(details)
            box.setStandardButtons(QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No)
            box.setDefaultButton(QMessageBox.StandardButton.No)
            if box.exec()!=QMessageBox.StandardButton.Yes:return
        self.submit('export',confirmation=report.get('confirmation') if clipped else None,
                    destination=str(self.destination) if self.destination else None)
