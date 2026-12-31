"""Optional lossless source checkpoints inside the verified export worker only."""
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class Signals:
    limit = 64_000_000

    def __init__(self, ctx, previous, signature):
        self.ctx = ctx
        self.previous = previous
        self.used = 0
        self.session = json.dumps(signature, sort_keys=True).encode()

    def key(self, *parts):
        digest = hashlib.sha256(b'meteor-signal-v1' + self.session)
        for value in parts:
            if isinstance(value, np.ndarray):
                if value.dtype.hasobject:
                    raise TypeError('non-numeric signal')
                digest.update(str((value.dtype.str,value.shape)).encode())
                digest.update(memoryview(np.ascontiguousarray(value)).cast('B'))
            else:
                digest.update(repr(value).encode('utf8'))
            digest.update(b'\0')
        return 'roi-' + digest.hexdigest()

    def load(self, key, size, *, sphere=False):
        """Never deserialize objects. Validate digest and all dimensions before use."""
        if not self.previous:return
        try:
            manifest = self.previous/(key+'.json')
            if manifest.stat().st_size > 65536:return
            meta = json.loads(manifest.read_bytes())
            if meta['key'] != key:return
            binary = self.previous/(key+'.bin')
            with binary.open('rb') as stream:
                raw = stream.read(self.limit+1)
            if len(raw)>self.limit or hashlib.sha256(raw).hexdigest()!=meta['sha256']:return
            records=[]
            offset=0
            for x,y,w,h in meta['boxes']:
                if not all(type(n) is int for n in (x,y,w,h)):return
                if min(x,y)<0 or min(w,h)<1 or x+w>size[0] or y+h>size[1]:return
                values=[]
                for channels in ((1,3) if sphere else (3,1,3,0)):
                    count=w*h*max(1,channels)
                    dtype=np.dtype(np.float32 if channels else np.bool_)
                    if count*dtype.itemsize>len(raw)-offset:return
                    v=np.frombuffer(raw,dtype,count,offset)
                    offset+=v.nbytes
                    if not np.isfinite(v).all():return
                    values.append(v.reshape((h,w,3) if channels==3 else (h,w)).copy())
                records.append((np.s_[y:y+h,x:x+w],*values))
            if offset==len(raw) and records:return records
        except (OSError,TypeError,KeyError,OverflowError,ValueError):
            return

    def save(self,key,records):
        if not records:return
        boxes=[]
        nbytes=0
        for (ys,xs),*arrays in records:
            boxes.append(list(map(int,(xs.start,ys.start,xs.stop-xs.start,ys.stop-ys.start))))
            for v in arrays:
                if v.dtype not in (np.bool_,np.float32):return
                nbytes+=v.nbytes
        if nbytes+self.used>self.limit or len(boxes)>1024:return
        try:
            dest=self.ctx.job/(key+'.bin')
            if dest.exists():return
            self.ctx.space(nbytes+1_000_000)
            self.used+=nbytes
            digest=hashlib.sha256()
            with dest.open('xb') as stream:
                for _,*arrays in records:
                    for v in arrays:
                        data=memoryview(np.ascontiguousarray(v)).cast('B')
                        digest.update(data)
                        stream.write(data)
            self.ctx.write_json(self.ctx.job/(key+'.json'),dict(key=key,boxes=boxes,sha256=digest.hexdigest()))
        except (OSError,ValueError):
            # Optional cache pressure must never prevent delivery.
            return

    def sphere(self, original):
        def resample(polygon,source,model,source_icc,base_icc,adobe,size,cancelled,**options):
            self.ctx.check()
            key=self.key('sphere',str(source),polygon,model,size,adobe,options)
            saved=self.load(key,size,sphere=True)
            if saved:
                self.ctx.progress('复用流星投影 · '+Path(source).name)
                for item in saved:
                    self.ctx.check()
                    yield item[0],item[1].copy(),item[2].copy()
                self.save(key,saved)
                return
            records=[]
            total=self.used
            for area,a,flux in original(polygon,source,model,source_icc,base_icc,adobe,size,cancelled,**options):
                total+=a.nbytes+flux.nbytes
                if total<=self.limit:records.append((area,a.copy(),flux.copy()))
                else:records.clear()
                yield area,a,flux
            self.save(key,records)
        return resample


@contextmanager
def capture(ctx,previous,signature):
    # Only in the single-purpose export subprocess, after resume_files checked
    # all settings and source hashes. Re-run sky clipping and delivery checks.
    from meteor_align import formal_meteor_export as formal
    store=Signals(ctx,previous,signature)
    original=formal._resample
    ctx.source_checkpoint=store
    formal._resample=store.sphere(original)
    try:yield
    finally:
        formal._resample=original
        del ctx.source_checkpoint
