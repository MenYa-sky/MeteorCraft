import os
from contextlib import contextmanager
from pathlib import Path
import numpy as np,tifffile
from tempfile import TemporaryDirectory

def check(cancel):
 if cancel(): raise InterruptedError("cancelled")
def create(f,h,w,icc):
 return tifffile.memmap(f,shape=(h,w,4),dtype=np.uint16,photometric='rgb',extrasamples='unassalpha',iccprofile=icc,bigtiff=w*h*8>=4000000000)
def close(array):
 array._mmap.close()
def remap(src,y,stop,mode):
    step=src.strides[0]
    return np.memmap(src.filename,dtype=src.dtype,mode=mode,offset=src.offset+y*step,shape=(stop-y,*src.shape[1:]))
@contextmanager
def band(src,y,stop,mode='r+'):
    block=remap(src,y,stop,mode)
    try:yield block
    finally:close(block)
@contextmanager
def publish(final,work,stereo,H,W,cancel,validate=lambda:None,icc=None):
 # One work directory on the destination volume. Rename only after validation.
 check(cancel)
 if final.exists():raise FileExistsError(final)
 with TemporaryDirectory(dir=work) as folder:
    tmp=Path(folder)
    output=tmp/'prepared.tif'
    stage=create(output,H,W,icc) if stereo else np.memmap(tmp/'stage.bin',mode='w+',dtype=np.uint16,shape=(H,W,4))
    box=[]
    try:
        yield stage,box
        check(cancel)
        x0,y0,x1,y1=box
        if not (0<=x0<x1<=W and 0<=y0<y1<=H):raise ValueError("output bounds")
        if not stereo:
            dst=create(output,y1-y0,x1-x0,icc)
            try:
                for i in range(y0,y1,128):
                    check(cancel)
                    end=min(i+128,y1)
                    with band(stage,i,end,'r') as src,band(dst,i-y0,end-y0) as row:
                        row[:]=src[:,x0:x1]
                dst.flush()
            finally:close(dst)
        else:
            if box!=[0,0,W,H]:raise ValueError('stereo bounds')
            stage.flush()
    finally:close(stage)
    with tifffile.TiffFile(output) as tf:
        a=tf.pages[0]
        if not icc or not a.tags.get(34675) or a.tags[34675].value!=icc:raise ValueError('写出 ICC 校验失败')
        if a.shape!=(y1-y0,x1-x0,4) or a.dtype!=np.uint16 or a.extrasamples!=(2,):raise ValueError('unexpected TIFF format')
    validate()
    check(cancel)
    if os.name!='nt':raise OSError('Windows no-replace rename required')
    output.rename(final)
