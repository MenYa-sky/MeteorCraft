"""局部预览检查点；绑定输入、参数和代码，完成文件才发布指针。"""
from pathlib import Path
import hashlib,json,os,stat,time
import numpy as np
from .project import save_project,signature

ROOT=Path(__file__).resolve().parents[1]


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def plain_checkpoint_path(path):
    path=Path(path)
    if path.resolve()!=path:
        raise ValueError('检查点路径不能通过符号链接或目录联接')
    try: info=path.lstat()
    except FileNotFoundError: return path
    if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0)&0x400:
        raise ValueError('检查点路径不能通过符号链接或目录联接')
    return path


class LocalCheckpoint:
    def __init__(self,folder,recipe,settings,dependencies,*,strict_resume=False):
        from .storage import task_data_path
        self.folder=plain_checkpoint_path(task_data_path(Path(folder).absolute()))
        self.array_folder=plain_checkpoint_path(task_data_path(self.folder/'frames'))
        if strict_resume and (not self.folder.is_dir() or not self.array_folder.is_dir()):
            raise ValueError('缺少原任务检查点目录，需重新计算')
        self.folder.mkdir(parents=True,exist_ok=True)
        lock_path=plain_checkpoint_path(self.folder/'active.lock')
        self.lock=lock_path.open('r+b' if strict_resume else 'a+b')
        try:
            if lock_path.stat().st_size==0 and not strict_resume:self.lock.write(b'0');self.lock.flush()
            self.lock.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:self.lock.close();raise ValueError('该任务仍在运行，不能同时恢复')
        try:
            code={str(p.relative_to(ROOT)):file_hash(p) for p in sorted((ROOT/'meteor_align').rglob('*.py'))}
            for script in ('meteorcraft_export_job',):
                name=f'scripts/{script}.py'
                code[name]=file_hash(ROOT/name)
            binding=dict(recipe=str(Path(recipe).resolve()),settings=settings,inputs=[signature(p) for p in dependencies],code=code)
            normalized=json.dumps(binding,sort_keys=True)
            self.key=hashlib.sha256(normalized.encode()).hexdigest()
            request=plain_checkpoint_path(self.folder/'request.json')
            if request.exists() or strict_resume:
                old=json.loads(request.read_text(encoding='utf-8'))
                if old['key']!=self.key or json.dumps(old['binding'],sort_keys=True)!=normalized:
                    raise ValueError('任务的输入、构图参数或程序已变化，不能复用旧检查点；请新建任务')
            else:save_project(request,dict(key=self.key,binding=binding))
            self.array_folder.mkdir(parents=True,exist_ok=True)
            self.last_write=time.monotonic();self.last_index=0
            self.strict_resume=strict_resume
            self.restored_index=None
            self.resume_index=None
            self.resume_checksum=None
            self.source_ids=None
        except BaseException:
            self.close()
            raise

    def due(self,index,total):
        return index==total or (index-self.last_index>=5 and time.monotonic()-self.last_write>=120)

    def write(self,index,checks,icc,arrays):
        # 新任务固定三个轮换槽位；先写完整的新槽位，再原子发布恢复指针。
        pointer=plain_checkpoint_path(self.folder/'checkpoint.json')
        current=json.loads(pointer.read_text(encoding='utf-8')) if pointer.exists() else {}
        slot=(int(current.get('slot',-1))+1)%3
        name=f'frame-slot-{slot}.npz';path=plain_checkpoint_path(self.array_folder/name)
        pending=plain_checkpoint_path(self.array_folder/'frame.pending')
        with pending.open('wb') as f:
            np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
        checksum=file_hash(pending)
        pending.replace(path)
        record=dict(key=self.key,index=index,checks=checks,icc_hex=icc.hex() if icc else None,file=name,sha256=checksum,slot=slot,retention=3,array_folder=str(self.array_folder.resolve()))
        save_project(plain_checkpoint_path(self.folder/f'slot-{slot}.json'),record)
        save_project(pointer,record)
        self.last_write=time.monotonic();self.last_index=index

    def validate(self, *, source_ids=None, expected=None):
        p=plain_checkpoint_path(self.folder/'checkpoint.json')
        if not p.exists():
            if self.strict_resume:raise ValueError('恢复指针缺失，需重新计算')
            return None
        r=json.loads(p.read_text(encoding='utf-8'))
        if r['key']!=self.key:raise ValueError('检查点损坏或不匹配，请新建任务')
        if self.strict_resume:
            slot,index=r.get('slot'),r.get('index')
            if (type(slot) is not int or not 0<=slot<3 or type(index) is not int or not 1<=index<=len(source_ids)
                    or r.get('retention')!=3 or r.get('file')!=f'frame-slot-{slot}.npz'
                    or r.get('array_folder')!=str(self.array_folder)
                    or not isinstance(r.get('checks'),list) or len(r['checks'])!=index
                    or [row.get('id') for row in r['checks']]!=source_ids[:index]
                    or (expected and (index!=expected['index'] or r.get('sha256')!=expected['sha256']))):
                raise ValueError('恢复指针、轮换槽位或采样索引不一致，需重新计算')
            slot_record=plain_checkpoint_path(self.folder/f'slot-{slot}.json')
            if json.loads(slot_record.read_text(encoding='utf-8'))!=r:
                raise ValueError('恢复指针与轮换槽位记录不一致，需重新计算')
        folder=self.array_folder if r.get('array_folder') else self.folder
        path=plain_checkpoint_path(folder/r['file'])
        if path.parent!=folder:raise ValueError('检查点文件位置无效，请新建任务')
        if not path.is_file():raise ValueError('恢复数据缺失，请新建任务重新生成；工程校准与配方仍保留')
        if file_hash(path)!=r['sha256']:raise ValueError('检查点损坏或不匹配，请新建任务')
        return r,path

    def expect_resume(self,source_ids,expected):
        self.source_ids=source_ids
        self.resume_index=expected['index']
        self.resume_checksum=expected['sha256']

    def read(self):
        expected=dict(index=self.resume_index,sha256=self.resume_checksum) if self.strict_resume else None
        checked=self.validate(source_ids=self.source_ids,expected=expected)
        if checked is None:return None
        r,path=checked
        with np.load(path,allow_pickle=False) as data:arrays={k:data[k] for k in data.files}
        self.restored_index=self.last_index=r['index']
        return r,arrays

    def close(self):
        if not self.lock.closed:self.lock.close()
