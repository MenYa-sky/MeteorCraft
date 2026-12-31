"""Local-only support tools for the V2.1 settings and help dialogs."""
from localization import tr
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

from PyQt6.QtCore import QThread, Qt, QStandardPaths, pyqtSlot
from PyQt6.QtWidgets import (QApplication,QDialog,QDialogButtonBox,QFileDialog,QLabel,
    QMessageBox,QTextBrowser,QPushButton,QVBoxLayout)
from processing import ENGINE,ROOT,WORK,STORE
from controls import ComboBox
from task_center import live_job


def notices():
    return [('第三方声明',ENGINE/'THIRD_PARTY_NOTICES.md'),('GNU GPL v3',ENGINE/'LICENSE'),
            ('skyseg · MIT',ENGINE/'licenses/skyseg-MIT.txt'),
            ('tetra3 · Apache 2.0',ENGINE/'licenses/tetra3-Apache-2.0.txt')]


def about(host):
    dlg=QDialog(host)
    dlg.setWindowTitle('关于 MeteorCraft')
    box=QVBoxLayout(dlg)
    box.setContentsMargins(20,18,20,16)
    box.setSpacing(12)
    title=QLabel('MeteorCraft   1.4.0')
    title.setStyleSheet('font-size:18px;font-weight:600')
    box.addWidget(title)
    box.addWidget(QLabel(tr('作者 门涯 · 愿每一道划过夜空的微光都被妥善留存。')))
    box.addWidget(QLabel('Qt 6.9.2   ·   Direct3D 11   ·   GNU GPL v3'))
    selector=ComboBox()
    selector.addItems([name for name,_ in notices()])
    body=QTextBrowser()
    body.setOpenLinks(False)
    body.setStyleSheet('QTextBrowser{background:#191a1c;padding:10px;border:1px solid #393b3e}')
    def display(index):
        try:text=notices()[index][1].read_text(encoding='utf-8-sig')
        except (OSError,UnicodeError) as exc:text=str(exc)
        if index==0 and text.startswith('|'):
            from html import escape
            rows=[]
            for line in text.splitlines():
                if not line.startswith('|') or line.startswith('| ---'):continue
                tag='td' if rows else 'th'
                if tr('许可证')=='License':line=line.replace('、',', ')
                cells=''.join(f'<{tag}>{escape(tr(cell.strip()))}</{tag}>' for cell in line.strip('|').split('|'))
                rows.append('<tr>'+cells+'</tr>')
            note=text.split('---\n')[-1].strip()
            body.setHtml('<table width="100%" cellspacing="1" cellpadding="7">'+''.join(rows)+
                         '</table><p>'+escape(tr(note))+'</p>')
        else:body.setPlainText(text)
    selector.currentIndexChanged.connect(display)
    display(0)
    box.addWidget(selector)
    box.addWidget(body)
    close=QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    close.button(QDialogButtonBox.StandardButton.Close).setText(tr('关闭'))
    close.rejected.connect(dlg.reject)
    box.addWidget(close)
    dlg.resize(670,500)
    dlg.exec()


def save_log(path,text):
    path=Path(path)
    if not path.suffix:path=path.with_suffix('.log')
    if (path.suffix.lower()!='.log' or path.resolve().is_relative_to(ROOT/'.cache') or path.resolve().is_relative_to(WORK.parent)
            or path.resolve().is_relative_to(STORE)):
        raise ValueError('请在缓存与工程目录外新建 .log 文件')
    with path.open('x',encoding='utf-8') as output:output.write(text)
    return path


class Request(QThread):
    @pyqtSlot()
    def join_on_exit(self):
        # A Qt slot disconnects with the receiver. Binding wait directly can leave
        # a Python callback alive after the underlying QThread has been released.
        self.wait()

    def run(self):
        try:
            cmd=[str(Path(sys.executable).with_name('python.exe')),'-I','-B','-X','utf8',str(ROOT/'desktop/storage_service.py')]
            result=subprocess.run(cmd,cwd=WORK,input=json.dumps(self.request),encoding='utf8',
                capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW,check=True)
            self.reply=json.loads(result.stdout)
        except (OSError,ValueError,subprocess.SubprocessError) as exc:self.reply={'error':str(exc)}


def size(n):
    if n>=1024**3:return f'{n/1024**3:.1f} GiB'
    return f'{n/1048576:.2f} MiB' if n>=1048576 else f'{n:,} B'


def add_tools(host,dialog,form):
    status=QLabel()
    status.setWordWrap(True)
    status.setTextFormat(Qt.TextFormat.PlainText)
    status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    form.addRow(status)
    buttons=[]
    worker=Request(QApplication.instance())
    # A run may finish after the settings window closes. Never terminate a confirmed cleanup.
    dialog.finished.connect(lambda _:setattr(worker,'closed',True))
    worker.closed=False

    def start(action,kind=None,plan=None):
        if worker.isRunning():return
        if action in ('apply','plan') and (host.task or live_job(host)):
            status.setText(tr('有任务正在运行，完成或停止后再清理。'))
            return
        for b in buttons:b.setEnabled(False)
        status.setText(tr('正在读取…' if action!='apply' else '正在清理…'))
        worker.request=dict(action=action,kind=kind,plan=plan)
        worker.start()

    def finish():
        if worker.closed:return
        for b in buttons:b.setEnabled(True)
        if 'error' in worker.reply:
            status.setText(tr(worker.reply['error']))
            return
        result=worker.reply['result']
        action=worker.request['action']
        if action=='usage':
            cache,logs=result
            status.setText(tr(f"算法缓存  {size(cache['bytes'])}     软件日志  {size(logs['bytes'])}\n"
                           f"磁盘可用  {size(cache['filesystem_free_bytes'])}"))
            status.setToolTip(cache['path']+'\n'+logs['path'])
        elif action=='plan':
            if not result['items']:
                status.setText(tr('没有可清理的受管文件'))
                return
            confirm=QMessageBox(dialog)
            confirm.setWindowTitle('确认清理')
            confirm.setText(tr(f"清理 {len(result['items'])} 个受管文件 · {size(result['bytes'])}？"))
            confirm.setInformativeText('仅删除清单中的缓存或软件日志。操作不可撤销。')
            confirm.setDetailedText('\n'.join(f"{item['path']}    {size(item['bytes'])}" for item in result['items']))
            confirm.setStandardButtons(QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No)
            confirm.setDefaultButton(QMessageBox.StandardButton.No)
            if confirm.exec()==QMessageBox.StandardButton.Yes:start('apply',result['kind'],result)
            else:start('usage')
        elif action=='apply':
            status.setText(tr(f"已清理 {result['removed_count']} 个文件 · {size(result['removed_bytes'])}\n"
                           f"剩余占用  {size(result['usage']['bytes'])}"))
        elif action=='log':
            folder=QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
            name=f'MeteorCraft-{datetime.now():%Y%m%d-%H%M%S}.log'
            path,_=QFileDialog.getSaveFileName(dialog,tr('导出日志'),str(Path(folder)/name),'*.log')
            if not path:start('usage');return
            try:status.setText(tr('日志已导出 · '+str(save_log(path,result))))
            except (ValueError,OSError) as exc:status.setText(tr(str(exc)))
    worker.finished.connect(finish)
    def release(_):
        if worker.isRunning():worker.finished.connect(worker.deleteLater)
        else:worker.deleteLater()
    dialog.finished.connect(release)
    QApplication.instance().aboutToQuit.connect(worker.join_on_exit)
    for label,action,kind in [('导出日志…','log',None),('刷新存储占用','usage',None),
                              ('清理算法缓存…','plan','cache'),('清理软件日志…','plan','logs')]:
        b=QPushButton(label)
        b.clicked.connect(lambda _,a=action,k=kind:start(a,k))
        buttons.append(b)
        form.addRow(b)
    note=QLabel('日志仅保存到本机，分享前请检查内容。清理不涉及原片、工程、恢复副本或成品。')
    note.setWordWrap(True)
    form.addRow(note)
    return lambda:start('usage')
