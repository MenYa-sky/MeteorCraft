"""Local recovery snapshots and reference-only material management."""
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
from threading import Lock,Thread
import hashlib
import json
import os
import re
import uuid

from PyQt6.QtCore import QTimer,QItemSelectionModel
from PyQt6.QtWidgets import (QMessageBox,QFileDialog,QDialog,QVBoxLayout,QHBoxLayout,
                             QListWidget,QPushButton,QAbstractItemView,QLineEdit,QFormLayout,QDialogButtonBox)
from controls import ComboBox
from localization import tr,choose_item
import processing
from processing import STORE,ROLES,changed,restore,stamp,mark_offline,source_path
from project_package import _plain,ProjectLock as project_lock
import project_recovery

HOME=STORE/'recovery'
ROLES_CONTENT={'unclassified':'待确认','sky':'星空','mixed':'星空与地景','ground':'地景'}


class RecoveryWriter:
    """The UI captures JSON data. Hashing, copying and durable writes happen here."""
    def __init__(self):
        self.fence=Lock()
        self.epoch=0
        self.result=None
        self.payload=None
        self.material_hashes={}
        self.asset_hashes={}

    def invalidate(self):
        with self.fence:
            self.epoch+=1

    def start(self,path,payload,source,scope):
        self.result=Future()
        self.payload=payload
        result=self.result
        epoch=self.epoch

        def publish(commit):
            with self.fence:
                if self.epoch!=epoch:
                    return False
                commit()
                return True

        def run():
            try:
                saved=project_recovery.capture(path,payload,source,scope,(processing.STORE/'runs').resolve(),
                                         self.material_hashes,self.asset_hashes,publish)
                result.set_result((epoch,saved))
            except Exception as error:
                result.set_exception(error)

        Thread(target=run,name='MeteorCraft recovery',daemon=True).start()

    def complete(self):
        if not self.result or not self.result.done():
            return None
        result,self.result=self.result,None
        return result


def init(h):
    for name in ('recovery_lock','recovery_origin'):
        lock=getattr(h,name,None)
        if lock:
            lock.close()
        setattr(h,name,None)
    if not hasattr(h,'recovery_writer'):
        h.recovery_writer=RecoveryWriter()
    h.recovery_source=None
    h.recovery_record=None
    h.recovery_path=HOME/(uuid.uuid4().hex+'.json')
    h.auto_sky_stamp=None
    if not hasattr(h,'recovery_timer'):
        h.recovery_timer=QTimer(h)
        h.recovery_timer.timeout.connect(lambda:snapshot(h))
        h.recovery_timer.start(5000)
        if HOME.is_dir():
            Thread(target=project_recovery.collect_retired,args=(HOME,),daemon=True).start()


def bind_source(h,path,guard=None):
    """Remember the baseline at open/save time, before outside changes can go unnoticed."""
    try:
        source=project_recovery.source_record(path,guard.baseline if guard else None)
    except (OSError,ValueError):
        source=None
    if getattr(h,'recovery_source',None)!=source:
        h.recovery_writer.invalidate()
        h.recovery_record=None
        h.recovery_source=source


def retire(h):
    """Fence late workers and retire all generations on save, clean undo or discard."""
    writer=getattr(h,'recovery_writer',None)
    if writer:
        writer.invalidate()
    origin=getattr(h,'recovery_origin',None)
    paths=[h.recovery_path]
    if origin:
        paths.append(origin.path)
    retired=False
    for path in paths:
        try:
            path.unlink()
            retired=True
        except FileNotFoundError:
            pass
        except OSError as error:
            h.notice('恢复副本未退役 · '+str(error))
    for name in ('recovery_origin','recovery_lock'):
        lock=getattr(h,name,None)
        if lock:
            lock.close()
        setattr(h,name,None)
    h.recovery_record=None
    if retired and (not writer or not writer.result or writer.result.done()):
        Thread(target=project_recovery.collect_retired,args=(h.recovery_path.parent,),daemon=True).start()


def snapshot(h):
    writer=h.recovery_writer
    if h.doc==h.saved_doc:
        if h.recovery_lock or h.recovery_origin:
            retire(h)
        writer.complete()
        return
    if not h.preferences['recovery'] or h.closing:
        return
    path=getattr(h,'last_save',None)
    guard=getattr(h,'project_guard',None)
    if path and guard and guard.baseline:
        source=project_recovery.source_record(path,guard.baseline)
        if source!=h.recovery_source:
            bind_source(h,path,guard)
    result=writer.complete()
    if result:
        try:
            epoch,published=result.result()
            if published and epoch==writer.epoch:
                h.recovery_record=writer.payload
        except (ValueError,OSError,TypeError) as error:
            h.notice('自动恢复副本未保存 · '+str(error))
    if writer.result:
        return
    try:
        payload=json.dumps(h.doc,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')
        if payload==h.recovery_record:
            return
        if h.recovery_lock is None:
            HOME.mkdir(exist_ok=True,parents=True)
            h.recovery_lock=project_lock(h.recovery_path)
        writer.start(h.recovery_path,payload,h.recovery_source,getattr(h,'task_scope',None))
    except (ValueError,OSError,TypeError) as error:
        h.notice('自动恢复副本未保存 · '+str(error))


def recover(h):
    if h.task:return
    from datetime import datetime
    options={}
    for path in HOME.glob('*.json'):
        try:
            with project_lock(path):
                stat=path.stat()
                source,_=project_recovery.metadata(path)
            original=source.get('path') if isinstance(source,dict) else (
                source[0] if isinstance(source,list) and source else None)
            name=Path(original).name if isinstance(original,str) else ''
        except (OSError,ValueError,TypeError,AttributeError):
            continue
        when=datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
        label='   ·   '.join(part for part in (when,name,path.stem[:10]) if part)
        options[label]=path
    if not options:
        h.notice('没有可恢复的副本')
        return
    key,ok=choose_item(h,'恢复未保存工程','选择本机恢复时间',sorted(options,reverse=True),0,False)
    if not ok:return
    lock=None
    try:
        recovery_path=options[key]
        lock=project_lock(recovery_path)
        selected={}
        doc=restore(recovery_path,recovery=True,selected_record=selected)
        source,scope=selected['source'],selected['scope']
        state=project_recovery.source_state(source)
        conflict={'modified':'原工程自本次会话打开或保存后已被修改。',
                  'moved':'原工程已移到同目录的其他名称。',
                  'missing':'原工程已移走或在原位置找不到。'}.get(state)
        if conflict:
            answer=QMessageBox.question(h,tr('原工程已变化'),
                tr(conflict+' 要打开恢复副本并另存为独立工程吗？'),
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
            if answer!=QMessageBox.StandardButton.Yes:
                return
        if not h.confirm_leave():
            return
        h.replace_document(doc)
        h.recovery_source=source if isinstance(source,dict) else None
        if isinstance(scope,str) and re.fullmatch('[a-f0-9]{32}',scope):
            h.task_scope=scope
        h.recovery_origin,lock=lock,None
        notes=[]
        if count:=sum(1 for row in doc['photos'] if row.get('offline')):
            notes.append(f'{count} 张原片待重新关联')
        notes.extend(row['reason'] for row in doc['issues'] if row['path']=='恢复副本')
        h.notice('已打开恢复副本，请另存工程'+(' · '+' · '.join(notes) if notes else ''))
    except (OSError,ValueError,KeyError,TypeError,AttributeError,IndexError) as error:
        QMessageBox.warning(h,'无法恢复工程',str(error))
    finally:
        if lock:lock.close()


def auto_sky(h):
    h.sky_worker.start()


def missing(doc):
    result=[]
    for photo in doc['photos']:
        try:
            if photo.get('offline'):
                raise ValueError(photo['offline'])
            source_path(photo)
        except (OSError,ValueError):
            result.append(photo)
    return result


def invalidate(doc,photo):
    role=photo['role']
    if role=='base' and (doc['base'] or {}).get('id')!=photo['id']:return
    if role=='ha' and photo['id'] not in (doc.get('ha') or {}).get('info',{}):role='ha_draft'
    changed(doc,role)


def _original_digest(photo):
    from project_geometry import digest
    if photo.get('sha256'):
        return photo['sha256']
    try:
        path=source_path(photo)
        result=digest(path)
        source_path(photo)
        return result
    except (OSError,ValueError):
        return None


def _fingerprint(path):
    from project_geometry import digest
    _plain(path)
    current=stamp(path)
    result=digest(path)
    if stamp(path)!=current:
        raise ValueError('读取期间照片发生变化')
    return current,result


def _match(path,original,size):
    if _plain(path).st_size!=size:
        return None
    current,proof=_fingerprint(path)
    return current if proof==original else None


def _would_duplicate(doc,old,current):
    roles={row['role'] for row in doc['photos'] if row['stamp']==old}
    return any(row['stamp']!=old and row['role'] in roles
               and Path(row['path'])==Path(current[0]) for row in doc['photos'])


def _apply_relink(doc,links):
    from project_geometry import rebind_materials
    for old,(current,expected) in links.items():
        if _match(Path(current[0]),expected,old[1])!=current or _would_duplicate(doc,list(old),current):
            raise ValueError('原片位置或内容发生变化，请重新核对')
    pending=rebind_materials(doc,{old:current for old,(current,_) in links.items()})
    hashes={tuple(current):expected for current,expected in links.values()}
    for row in pending['photos']:
        if fingerprint:=hashes.get(tuple(row['stamp'])):
            row['sha256']=fingerprint
            row.pop('offline',None)
    if base:=pending.get('base'):
        if tuple(base['stamp']) in hashes:
            base.pop('offline',None)
    mark_offline(pending,trust_existing=True)
    doc.clear()
    doc.update(pending)


def relink_file(doc,photo,path):
    """Bind an explicitly selected exact original, including a renamed file."""
    original=_original_digest(photo)
    if not original:
        return False
    current=_match(Path(path).absolute(),original,photo['stamp'][1])
    if current is None:
        return False
    if _would_duplicate(doc,photo['stamp'],current):
        raise ValueError('该照片已用于同一组')
    _apply_relink(doc,{tuple(photo['stamp']):(current,original)})
    return True


def _relink_plan(doc,folder,rows):
    """Look up by size then digest, avoiding guesses about duplicate exact copies."""
    folder=Path(folder).absolute()
    if folder.resolve()!=folder or not folder.is_dir() or getattr(folder.lstat(),'st_file_attributes',0)&0x400:
        raise ValueError('原片目录不能通过链接或目录联接')
    expected={}
    for row in rows:
        identity=tuple(row['stamp'])
        if identity not in expected:
            expected[identity]=_original_digest(row)
    sizes={identity[1] for identity,proof in expected.items() if proof}
    by_size={size:[] for size in sizes}
    for root,dirs,names in os.walk(folder,followlinks=False):
        dirs[:]=[name for name in dirs if not (Path(root)/name).is_junction() and not (Path(root)/name).is_symlink()]
        for name in names:
            path=Path(root)/name
            if path.suffix.lower() not in ('.tif','.tiff'):
                continue
            try:
                size=_plain(path).st_size
            except (OSError,ValueError):
                continue
            if size in by_size:
                by_size[size].append(path)
    fingerprints={}
    for candidates in by_size.values():
        for path in candidates:
            try:
                current,proof=_fingerprint(path)
                fingerprints.setdefault((current[1],proof),[]).append(current)
            except (OSError,ValueError):
                continue
    links={}
    unmatched={}
    for identity,proof in expected.items():
        if not proof:
            unmatched[identity]='无原片摘要，请重新导入后核对相关结果'
            continue
        options=[current for current in fingerprints.get((identity[1],proof),[])
                 if not _would_duplicate(doc,list(identity),current)]
        if len(options)!=1:
            unmatched[identity]='发现多份相同副本，请单张选择' if options else '未找到内容一致的原片'
            continue
        links[identity]=(options[0],proof)
    # Two original rows of the same role must stay distinct after the whole plan.
    roles={}
    for row in doc['photos']:
        identity=tuple(row['stamp'])
        current=links.get(identity,(row['stamp'],None))[0]
        roles.setdefault((row['role'],Path(current[0])),set()).add(identity)
    for duplicates in roles.values():
        if len(duplicates)>1:
            for identity in links.keys()&duplicates:
                links.pop(identity)
                unmatched[identity]='与同一用途的其他照片重名，请单张选择'
    return links,unmatched


def relocate(doc,folder,rows,approve=None):
    links,unmatched=_relink_plan(doc,folder,rows)
    if not links:
        if unmatched:
            raise ValueError('\n'.join(f'{Path(key[0]).name} · {why}' for key,why in unmatched.items()))
        return 0
    if approve and not approve(links,unmatched):
        return 0
    _apply_relink(doc,links)
    return len(links)


def repair(h,doc):
    """Inspect offline originals during open without forcing a relink dialog."""
    rows=[row for row in doc['photos'] if row.get('offline')]
    if rows:
        h.notice(f'{len(rows)} 张原片待重新关联 · 文件 → 整理素材')


def clear_relative(p):
    if p.get('alignment',{}).get('method','relative')=='relative':
        p.pop('alignment',None)
        p.pop('problem',None)


def detach_anchor(doc,ids):
    for p in doc['photos']:
        if (p.get('group') or {}).get('anchor_id') in ids:
            p['group']=dict(p['group'],anchor_id=None)
            clear_relative(p)
            changed(doc,'meteor')


def group(doc,rows,parent):
    if any(p['role']!='meteor' for p in rows):
        QMessageBox.information(parent,'同镜头组','请选择使用同一相机和镜头的流星照片。')
        return False
    prior=rows[0].get('group') or {}
    dialog=QDialog(parent)
    dialog.setWindowTitle('同镜头分组')
    form=QFormLayout(dialog)
    fields={}
    for key,label in [('name','组名'),('camera','相机'),('lens','镜头与焦距'),('position','机位或构图')]:
        fields[key]=QLineEdit(prior.get(key,''))
        form.addRow(label,fields[key])
    anchor=ComboBox()
    anchor.addItem('逐张匹配共同底图',None)
    for row in rows:
        if row['enabled'] and not row.get('offline'):anchor.addItem(Path(row['path']).name,row['id'])
    anchor.setCurrentIndex(max(0,anchor.findData(prior.get('anchor_id'))))
    form.addRow('组内参考图',anchor)
    buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    if not dialog.exec():return False
    values={k:f.text().strip() for k,f in fields.items()}
    if not values['name']:return False
    values.update(anchor_id=anchor.currentData(),id=uuid.uuid4().hex)
    detach_anchor(doc,{row['id'] for row in rows})
    for row in rows:
        clear_relative(row)
        row['group']=values.copy()
    changed(doc,'meteor')
    return True


def change_role(doc,rows,role):
    ids={p['id'] for p in rows}
    if any(p['role']=='base' for p in rows):raise ValueError('外部底图请通过底图来源切换')
    if any((role=='meteor' or role=='pano') and p['channels']<3 for p in rows):
        raise ValueError('底图和流星合成需要 RGB 原片')
    paths=[Path(p['path']) for p in doc['photos'] if p['id'] in ids or p['role']==role]
    if len(set(paths))!=len(paths):raise ValueError('同一张照片不能重复用于同一用途')
    detach_anchor(doc,{p['id'] for p in rows if p['role']!=role})
    for p in rows:
        if p['role']==role:continue
        invalidate(doc,p)
        for k in ('samples','pairs','ha_mode','group','problem','alignment','detected'):
            p.pop(k,None)
        uid=hashlib.sha256((role+'|'+os.path.normcase(p['path'])).encode()).hexdigest()[:24]
        p.update(role=role,id=uid,candidates=[])
        if role in ('pano','meteor'):p.setdefault('content_role','unclassified')
        changed(doc,'ha_draft' if role=='ha' else role)


def remove(doc,ids):
    detach_anchor(doc,ids)
    for photo in doc['photos']:
        if photo['id'] in ids:invalidate(doc,photo)
    doc['photos']=[p for p in doc['photos'] if p['id'] not in ids]
    doc['issues']=[issue for issue in doc['issues'] if issue.get('offline_id') not in ids]


def manage(h,ids=None):
    package=h.doc.get('package') or {}
    offline=package.get('offline',[])
    if h.task or not (h.doc['photos'] or offline):return
    dlg=QDialog(h)
    dlg.setWindowTitle('整理素材 · 仅修改工程引用')
    dlg.resize(690,430)
    layout=QVBoxLayout(dlg)
    files=QListWidget()
    files.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    layout.addWidget(files)
    selected_ids=set(ids or ())
    offline_ids={photo['id'] for photo in missing(h.doc)}
    for p in h.doc['photos']:
        hint=p.get('classification_suggestion',{})
        role=ROLES_CONTENT.get(p.get('content_role'),'待确认')
        suggestion=ROLES_CONTENT.get(hint.get('suggested_role'))
        if role=='待确认' and suggestion and role!=suggestion:role+=' · 建议'+suggestion
        name=(p.get('group') or {}).get('name','')
        if p['id'] in offline_ids:
            role='离线 · 待重新关联'
        files.addItem(f"{ROLES[p['role']]}      {Path(p['path']).name}      {role}      {name}")
        item=files.item(files.count()-1)
        item.setToolTip(p['path']+'\n'+hint.get('reason',hint.get('error','')))
        if p['id'] in selected_ids:
            item.setSelected(True)
    for row in offline:
        files.addItem(f"{ROLES[row['role']]}      {Path(row['path']).name}      离线 · 旧工程待关联")
        files.item(files.count()-1).setToolTip(row['path'])
    if files.selectedItems():
        files.setCurrentItem(files.selectedItems()[0],QItemSelectionModel.SelectionFlag.NoUpdate)
    else:
        files.setCurrentRow(min(h.indices[0],files.count()-1))
    actions=QHBoxLayout()
    layout.addLayout(actions)
    def apply(action):
        count=len(h.doc['photos'])
        rows=[h.doc['photos'][i.row()] for i in files.selectedIndexes() if i.row()<count]
        pending=[i.row()-count for i in files.selectedIndexes() if i.row()>=count]
        if action=='repair':
            selected_offline=[photo for photo in rows if photo['id'] in offline_ids]
            rows=selected_offline or missing(h.doc)
            if pending or (not rows and offline):
                if not package.get('source'):
                    QMessageBox.information(dlg,tr('重新关联旧工程'),tr('旧工程来源副本缺失，请重新导入原工程。'))
                    return
                folder=QFileDialog.getExistingDirectory(dlg,tr('重新关联缺失素材 · 包含子目录'))
                if not folder:return
                dlg.accept()
                h.submit('relink_copy',folder=folder,indices=pending or list(range(len(offline))))
                return
        elif pending:
            QMessageBox.information(dlg,tr('整理素材'),tr('请先重新关联离线原片'))
            return
        if not rows:h.notice('没有匹配的素材');return
        ids=[p['id'] for p in rows]
        if action=='classify':
            online=[uid for uid in ids if uid not in offline_ids]
            if not online:
                h.notice('请先重新关联离线原片')
                return
            dlg.accept()
            h.submit('classify',ids=online)
            return
        doc=deepcopy(h.doc)
        picked=[p for p in doc['photos'] if p['id'] in ids]
        if action=='group':
            if not group(doc,picked,dlg):return
        elif action=='ungroup':
            detach_anchor(doc,ids)
            for p in picked:
                if p.pop('group',None):
                    clear_relative(p)
                    changed(doc,'meteor')
        elif action=='role':
            try:change_role(doc,picked,purpose.currentData())
            except ValueError as exc:QMessageBox.warning(dlg,'更改用途',str(exc));return
        elif action=='repair':
            repair_rows=[p for p in doc['photos'] if p['id'] in ids]
            folder=QFileDialog.getExistingDirectory(dlg,tr('重新关联缺失素材 · 包含子目录'))
            if not folder:return
            def approve_links(links,unmatched):
                message=QMessageBox(dlg)
                message.setWindowTitle(tr('核对重新关联'))
                message.setText(tr(f'匹配 {len(links)} 张原片 · {len(unmatched)} 张仍离线'))
                details=[f'{Path(key[0]).name} → {current[0]}' for key,(current,_) in links.items()]
                details.extend(f'{Path(key[0]).name} · {why}' for key,why in unmatched.items())
                message.setDetailedText('\n'.join(details))
                message.setStandardButtons(QMessageBox.StandardButton.Ok|QMessageBox.StandardButton.Cancel)
                message.setDefaultButton(QMessageBox.StandardButton.Ok)
                return message.exec()==QMessageBox.StandardButton.Ok
            try:
                if not relocate(doc,folder,repair_rows,approve_links):return
            except (ValueError,OSError) as error:
                QMessageBox.warning(dlg,'重新关联',str(error))
                return
        elif action=='remove':
            names='、'.join(ROLES[role] for role in ROLES if any(row['role']==role for row in picked))
            if QMessageBox.question(dlg,'移除所选用途',f'移除 {len(rows)} 条所选用途引用（{names}）？')!=QMessageBox.StandardButton.Yes:return
            remove(doc,set(ids))
        else:
            for p in doc['photos']:
                if p['id'] in ids:
                    value=list(ROLES_CONTENT)[choice.currentIndex()]
                    from material_classification import confirm
                    confirm(doc, p, value)
        dlg.accept()
        h.checkpoint()
        h.doc=doc
        h.indices=[0]*5
        h.assetBin='all'
        h.query=''
        h.go(0)
    choice=ComboBox()
    choice.addItems(ROLES_CONTENT.values())
    actions.addWidget(choice)
    for name,action in [('确认分类','apply'),('重新分析','classify'),('重新关联缺失素材…','repair'),('移除所选用途','remove')]:
        b=QPushButton(name)
        b.clicked.connect(lambda _,a=action:apply(a))
        actions.addWidget(b)
    second=QHBoxLayout()
    layout.addLayout(second)
    purpose=ComboBox()
    for key in ('pano','ha','meteor'):purpose.addItem(ROLES[key],key)
    second.addWidget(purpose)
    for title,action in [('更改用途','role'),('同镜头分组…','group'),('取消分组','ungroup')]:
        button=QPushButton(title)
        button.clicked.connect(lambda _,a=action:apply(a))
        second.addWidget(button)
    dlg.exec()
    dlg.deleteLater()
