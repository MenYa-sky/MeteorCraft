"""Faster full verification, no persisted cache and no new photo matching."""
from .parallel import preview_pool
import os,time
import numpy as np
from .star_verification import Job, key, compact, checked, read6, Mapper
from .seam22 import propose, preflight
from .find25 import blocks, batch, groups
from .point_mapping import viable
from .gates25 import Trial, check
from meteor_align.performance import workers
clock=time.perf_counter
def verify(job,raw,r,stop):
    if stop():raise InterruptedError()
    test=preflight(job,raw,r)
    if isinstance(test,str):return None
    r['residual']=test
    dx=np.linalg.norm(np.subtract(r['other'],r['xy']))
    r['radius']=int(np.ceil(3.5+2.36*dx))
    nc,passed=job.pair(r,raw)
    ctx=Trial(job,raw,r,stop)
    test=check(ctx,r)
    approved=None
    if test=='safe':
        a=preflight(job,raw,r)
        if isinstance(a,str):test=a
        else:
            r['residual']=a
            if passed:approved=r
    elif (passed and test in ('neighbour','core') and min(nc[:2])>.87 and
          dx<6.5 and r['support']>=40 and r['snr']>9):
        for margin in (5.,6.5,8.):
            q=dict(r,balanced=True,radius=int(np.ceil(margin+1.22*dx)))
            if check(ctx,q)=='safe':
                approved=dict(q,reversed=False)
                test='symmetric'
                break
    return approved,dict(record=r,ncc=nc.tolist(),pass13=passed,gate=test),ctx.rendered

def snapshot(paths):
    return [(st.st_size,st.st_mtime_ns,st.st_dev,st.st_ino) for st in (p.stat() for p in paths)]
def plan(b,stop=lambda:False,*,lanes=None,review_lanes=None):
    t=clock()
    if stop():raise InterruptedError()
    sig=key(b)
    if b.get('field19') is not None:return dict(sig=sig,active=[],reason='separate field in use',seconds=0)
    job=Job(b)
    original=snapshot(job.paths)
    raw=[]
    for path in job.paths:
        if stop():raise InterruptedError()
        raw.append(read6.raw(path))
    first=clock()
    cells=blocks(job)
    job.centers=viable(job,cells,stop)
    batches=list(groups(cells))
    count=workers(128*1024**2,limit=8)
    lanes=min(count,lanes or 6)
    review_lanes=min(count,review_lanes or 4)
    rows=[]; eligible=area=0
    t0=clock()
    with preview_pool(lanes) as pool:
        for seq,n,px in pool.map(lambda v:batch(job,raw,v,stop),batches):
            rows.extend(seq);eligible+=n;area+=px
    t1=clock()
    if stop():raise InterruptedError()
    p=propose(job,dict(rows=[r for _,r in sorted(rows,key=lambda z:z[0])]))
    t2=clock()
    approved=[];details=[];blends=0
    with preview_pool(review_lanes) as pool:
        for out in pool.map(lambda v:verify(job,raw,v,stop),p):
            if out is None:continue
            choice,data,n=out
            if choice is not None:approved.append(choice)
            details.append(data)
            blends+=n
    if stop():raise InterruptedError()
    if key(b)!=sig or snapshot(job.paths)!=original:raise ValueError('stale input')
    done=clock()
    sections=dict(read=first-t,blocks=t0-first,search=t1-t0,propose=t2-t1,trial=done-t2,
                  workers=[lanes,review_lanes],native=job.centers is not None,eligible=eligible,area=area,candidates=len(p),blends=blends)
    return dict(sig=sig,active=approved,seconds=done-t,find=t2-t,blocks=len(cells),checks=details,sections=sections)
