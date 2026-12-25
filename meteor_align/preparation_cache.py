"""准备阶段按步骤保存；输入、参数和代码变化时拒绝复用。"""
from .i18n import tr
from pathlib import Path
import json,uuid
import numpy as np
from .local_checkpoint import LocalCheckpoint,file_hash
from .project import save_project
from .storage import task_data_path


class PreparationCache:
    def __init__(self,folder,project,inputs,settings):
        self.folder=task_data_path(folder);self.guard=LocalCheckpoint(self.folder,project,settings,inputs)
        self.hits=0

    def read(self,name):
        pointer=self.folder/(name+'.json')
        if not pointer.exists():return None
        record=json.loads(pointer.read_text(encoding='utf-8'));path=(self.folder/record['file']).resolve()
        if path.parent!=self.folder.resolve() or record['key']!=self.guard.key or file_hash(path)!=record['sha256']:raise ValueError(tr('准备检查点损坏，请新建准备任务'))
        self.hits+=1
        if record['format']=='arrays':
            with np.load(path,allow_pickle=False) as data:return {k:data[k] for k in data.files}
        return json.loads(path.read_text(encoding='utf-8'))

    def write(self,name,value,arrays=False):
        path=self.folder/(name+'-'+uuid.uuid4().hex[:10]+('.npz' if arrays else '.data.json'))
        if arrays:
            with path.open('xb') as f:np.savez(f,**value)
        else:save_project(path,value)
        save_project(self.folder/(name+'.json'),dict(key=self.guard.key,file=path.name,sha256=file_hash(path),format='arrays' if arrays else 'json'))

    def close(self):self.guard.close()
