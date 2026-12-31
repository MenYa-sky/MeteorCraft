"""One isolated, pinned settings operation. No engine imports in the UI process."""
import json
import os
from pathlib import Path
import re
import stat
import sys
from datetime import datetime

sys.path.insert(0,str(Path(__file__).resolve().parent))
from app_runtime import LOGS
from processing import ROOT,ENGINE,BASELINE,WORK


def tail(path,limit):
    try:
        info=path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or path.resolve()!=path
                or getattr(info,'st_file_attributes',0)&0x400):return ''
        with path.open('rb') as stream:
            stream.seek(max(0,info.st_size-limit))
            if info.st_size>limit:stream.readline(limit)
            return stream.read(limit).decode('utf8',errors='replace')
    except OSError:return ''


def redact(text):
    text=re.sub(r'(?i)\b(authorization|password|token|secret|api[_-]?key)(["\s:=]+)[^\r\n]+',r'\1\2[hidden]',text)
    text=re.sub(r'(?i)(?:[a-z]:[\\/]|\\\\)[^\n\r"<>|]*', '[local path]',text)
    return text


def software_log(service):
    from task_center import recent
    source=service.diagnostic_log(LOGS/'MeteorCraft.log')
    body=['MeteorCraft 1.4.0 · Desktop / Qt 6.9.2 · D3D11\n',source,
          '\n[Desktop]\n',tail(LOGS/'desktop.log',256*1024)]
    # Include worker failures even when the UI crashed before recording their task.
    runs=[]
    for directory in WORK.iterdir():
        if not re.fullmatch('[0-9a-f]{32}',directory.name) or directory.resolve()!=directory:continue
        path=directory/'run.log'
        try:info=path.lstat()
        except OSError:continue
        if info.st_size:runs.append((info.st_mtime,path))
    body.append('\n[Tasks]\n')
    for row in recent():
        body.append(f"{row['id'][:8]} {row['kind']} {row['state']} {row['seconds']}s {row['status'][:500]}\n")
    for when,path in sorted(runs,reverse=True)[:24]:
        body.append(f'\n[{datetime.fromtimestamp(when):%Y-%m-%d %H:%M:%S} {path.parent.name[:8]}]\n')
        body.append(tail(path,32*1024))
    return redact(''.join(body))


def execute(service,action,kind=None,plan=None):
    if action=='usage':return [service.usage(k) for k in ('cache','logs')]
    if action=='log':return software_log(service)
    if action=='plan':return service.plan_cleanup(kind)
    if action=='apply':
        import msvcrt
        with (WORK/'compute.lock').open('a+b') as lock:
            lock.seek(0)
            try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:raise ValueError('有任务正在运行，完成或停止后再清理。')
            if plan['kind']!=kind:raise ValueError('清理类型已变化')
            return service.apply_cleanup(plan)
    raise ValueError('无效的存储操作')


def main():
    os.environ.update(METEOR_CACHE_ROOT=str(WORK/'backend'),METEOR_CONFIG_HOME=str(WORK/'settings'),
                      OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    from app_runtime import bind
    bind(ENGINE,BASELINE)
    from meteorcraft_ui.backend.settings import SettingsBackend
    request=json.load(sys.stdin)
    return execute(SettingsBackend(ENGINE),**request)


if __name__=='__main__':
    try:response={'result':main()}
    except Exception as exc:response={'error':str(exc) or type(exc).__name__}
    print(json.dumps(response,ensure_ascii=False))
