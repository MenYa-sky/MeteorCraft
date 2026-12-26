"""One small cache slot per image/kind, validated by exact input/settings key."""
from .i18n import tr
from pathlib import Path
import hashlib,logging,os,uuid
import numpy as np
from .storage import CacheSpaceError, cache_file, cache_write


def location(kind,path):
    from .storage import cache_dir
    folder=cache_dir('analysis')
    return cache_file(folder/(kind+'-'+hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()+'.npz'))

def digest(key):return hashlib.sha256(repr(key).encode()).hexdigest()

def get(kind,path,key):
    try:
        dest=location(kind,path)
        with np.load(dest,allow_pickle=False) as data:
            if str(data['key'])==digest(key):
                value=data['value'].copy()
                os.utime(dest, None)
                return value
    except (OSError,ValueError,KeyError):pass
    return None

def put(kind,path,key,value):
    data=np.asarray(value)
    try:
        dest=location(kind,path);temp=dest.with_suffix('.'+uuid.uuid4().hex+'.tmp')
        with cache_write(data.nbytes + data.nbytes // 100 + 4096):
            try:
                with temp.open('wb') as stream:np.savez_compressed(stream,key=digest(key),value=data)
                os.replace(temp,cache_file(dest))
            finally:
                temp.unlink(missing_ok=True)
    except CacheSpaceError:
        # Analysis is still usable when this disposable copy cannot be stored.
        return
    except OSError as error:
        logging.getLogger(__name__).warning(tr("跳过分析缓存写入（%s）：%s"), path, error)
